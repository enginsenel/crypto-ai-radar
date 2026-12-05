from __future__ import annotations

import math, sqlite3, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI
from fastapi.responses import FileResponse
from lightgbm import LGBMClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT=Path(__file__).resolve().parent
DB_PATH=ROOT/"bist_vast.db"
IST=ZoneInfo("Europe/Istanbul")
YAHOO="https://query1.finance.yahoo.com/v8/finance/chart"
app=FastAPI(title="BIST VaST RADAR",version="0.2.0")

# Liquid BIST universe for the MVP. We will sync exact quarterly BIST100 membership later.
UNIVERSE=[
"AEFES","AGHOL","AHGAZ","AKBNK","AKCNS","AKFYE","AKSA","AKSEN","ALARK","ALBRK",
"ALTNY","ANHYT","ANSGR","ARCLK","ASELS","ASTOR","AYGAZ","BERA","BIMAS","BINHO",
"BRSAN","BRYAT","BTCIM","CANTE","CCOLA","CIMSA","CVKMD","CWENE","DOAS","DOHOL",
"ECILC","ECZYT","EGEEN","EGGUB","EKGYO","ENERY","ENJSA","ENKAI","ENTRA","EREGL",
"EUREN","FENER","FROTO","GARAN","GLRMK","GLYHO","GRSEL","GUBRF","GWIND","HALKB",
"HEKTS","ISCTR","ISDMR","ISMEN","KARSN","KATMR","KCAER","KCHOL","KORDS","KRDMD",
"LMKDC","MAVI","MGROS","MPARK","OBAMS","ODAS","OTKAR","OYAKC","PAHOL","PETKM",
"PGSUS","RGYAS","RYSAS","SAHOL","SASA","SISE","SNGYO","SOKM","TABGD","TAVHL",
"TCELL","TCKRC","THYAO","TKFEN","TOASO","TRALT","TRENJ","TRGYO","TRMET","TSKB",
"TTKOM","TTRAK","TUKAS","TUPRS","TURSG","ULKER","VAKBN","VESTL","YKBNK","ZOREN"
]
UNIVERSE=list(dict.fromkeys(UNIVERSE))

DATA_CACHE={}
CACHE_TTL=60*30
SCAN_LOCK=threading.Lock()
SCAN_RUNNING=False
LAST_SCAN=None
BACKTEST_CACHE={"data":None,"created_at":0}
BACKTEST_TTL=6*60*60
BACKTEST_RUNNING=False
BACKTEST_LOCK=threading.Lock()

def db():
    con=sqlite3.connect(DB_PATH,check_same_thread=False)
    con.row_factory=sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS picks(
      scan_date TEXT NOT NULL, rank INTEGER NOT NULL, symbol TEXT NOT NULL,
      score REAL NOT NULL, probability REAL NOT NULL, close REAL NOT NULL,
      rsi REAL, rel20 REAL, volume_z REAL, volatility REAL,
      next_close REAL, next_return REAL, settled INTEGER DEFAULT 0,
      PRIMARY KEY(scan_date,rank))""")
    con.execute("""CREATE TABLE IF NOT EXISTS scans(
      scan_date TEXT PRIMARY KEY, created_at INTEGER, model_auc REAL,
      balanced_accuracy REAL, universe_count INTEGER, market_regime TEXT,
      xu100_return20 REAL, xu100_last REAL, xu100_return1 REAL,
      xu100_up_probability REAL, xu100_model_balanced_accuracy REAL)""")
    con.execute("""CREATE TABLE IF NOT EXISTS universe_scores(
      scan_date TEXT NOT NULL, symbol TEXT NOT NULL, score REAL NOT NULL,
      probability_1d REAL, probability_3d REAL, probability_5d REAL,
      close REAL, day_return REAL, rel20 REAL, volume_z REAL, rsi REAL,
      PRIMARY KEY(scan_date,symbol))""")
    for col in ("probability_3d","probability_5d"):
        try: con.execute(f"ALTER TABLE picks ADD COLUMN {col} REAL")
        except Exception: pass
    con.commit(); return con

def fetch_daily(symbol,range_="2y"):
    key=(symbol,range_)
    now=time.time()
    if key in DATA_CACHE and now-DATA_CACHE[key][0]<CACHE_TTL:
        return DATA_CACHE[key][1].copy()
    ticker=symbol if symbol.startswith("^") or symbol.endswith(".IS") else symbol+".IS"
    url=f"{YAHOO}/{ticker}"
    r=requests.get(url,params={"range":range_,"interval":"1d","includePrePost":"false","events":"div,splits"},timeout=10,
                   headers={"User-Agent":"Mozilla/5.0"})
    r.raise_for_status(); j=r.json()["chart"]["result"][0]
    ts=j.get("timestamp") or []; q=j["indicators"]["quote"][0]; adj=(j["indicators"].get("adjclose") or [{}])[0].get("adjclose")
    rows=[]
    for i,t in enumerate(ts):
        try:
            close=float((adj or q["close"])[i]); open_=float(q["open"][i]); high=float(q["high"][i]); low=float(q["low"][i]); vol=float(q["volume"][i] or 0)
            if not all(np.isfinite([close,open_,high,low])): continue
            rows.append({"time":int(t),"date":datetime.fromtimestamp(t,timezone.utc).date().isoformat(),
                         "open":open_,"high":high,"low":low,"close":close,"volume":vol})
        except Exception: pass
    if not rows: raise RuntimeError("bos veri")
    df=pd.DataFrame(rows).drop_duplicates("date").sort_values("time").reset_index(drop=True)
    DATA_CACHE[key]=(now,df.copy()); return df

def rsi(s,n=14):
    d=s.diff(); up=d.clip(lower=0).rolling(n).mean(); dn=(-d.clip(upper=0)).rolling(n).mean()
    rs=up/dn.replace(0,np.nan); return (100-100/(1+rs)).fillna(50)

def features(df,bench=None):
    c=df.close; v=df.volume
    x=pd.DataFrame(index=df.index)
    for n in (1,2,3,5,10,20,60): x[f"ret{n}"]=c.pct_change(n)
    for n in (5,10,20,50,100,200):
        ema=c.ewm(span=n,adjust=False).mean(); x[f"ema{n}"]=c/ema-1
    x["rsi7"]=(rsi(c,7)-50)/50; x["rsi14"]=(rsi(c,14)-50)/50; x["rsi28"]=(rsi(c,28)-50)/50
    ret=c.pct_change()
    for n in (10,20,60): x[f"vol{n}"]=ret.rolling(n).std()
    x["range"]=(df.high-df.low)/c
    x["body"]=(df.close-df.open)/df.open
    x["volume_z"]=(v-v.rolling(20).mean())/v.rolling(20).std()
    x["volume_ratio"]=v/v.rolling(20).mean()
    x["breakout20"]=c/c.rolling(20).max()-1
    x["drawdown60"]=c/c.rolling(60).max()-1
    x["ma20_50"]=c.rolling(20).mean()/c.rolling(50).mean()-1
    if bench is not None and len(bench):
        b=bench.set_index("date").close
        tmp=pd.Series(df.date.map(b),index=df.index,dtype=float)
        x["rel5"]=c.pct_change(5)-tmp.pct_change(5)
        x["rel20"]=c.pct_change(20)-tmp.pct_change(20)
    else:
        x["rel5"]=0; x["rel20"]=0
    return x.replace([np.inf,-np.inf],np.nan)

def load_universe():
    out={}
    with ThreadPoolExecutor(max_workers=12) as ex:
        fut={ex.submit(fetch_daily,s):s for s in UNIVERSE}
        for f in as_completed(fut):
            s=fut[f]
            try:
                d=f.result()
                if len(d)>=260: out[s]=d
            except Exception: pass
    return out

def train_and_rank():
    bench=fetch_daily("XU100.IS")
    data=load_universe()
    frames=[]; latest=[]; fcols=None
    for sym,df in data.items():
        X=features(df,bench)
        z=X.copy()
        for h in (1,3,5):
            y=df.close.shift(-h)/df.close-1
            z[f"target_{h}d"]=(y>0).astype(int)
        z["date"]=df.date; z["symbol"]=sym
        z=z.dropna()
        if len(z)<180: continue
        fcols=list(X.columns)
        frames.append(z.iloc[:-5].tail(360))
        last=X.iloc[[-1]].copy()
        if last.isna().any(axis=None): continue
        last["symbol"]=sym; last["date"]=df.date.iloc[-1]; last["close"]=df.close.iloc[-1]
        last["day_return"]=float(df.close.pct_change().iloc[-1])
        last["rsi_raw"]=float(rsi(df.close,14).iloc[-1]); latest.append(last)
    if not frames or not latest: raise RuntimeError("Yeterli BIST verisi alinamadi")

    train=pd.concat(frames,ignore_index=True).dropna().sort_values("date").reset_index(drop=True)
    cutoff=max(1000,int(len(train)*0.82))
    tr=train.iloc[:cutoff]; va=train.iloc[cutoff:]
    latest_df=pd.concat(latest,ignore_index=True)
    metrics={}
    for h in (1,3,5):
        target=f"target_{h}d"
        model=LGBMClassifier(n_estimators=320,learning_rate=.03,num_leaves=31,min_child_samples=55,
            subsample=.85,subsample_freq=1,colsample_bytree=.82,reg_alpha=.15,reg_lambda=.5,
            class_weight="balanced",random_state=42+h,n_jobs=2,verbosity=-1)
        model.fit(tr[fcols],tr[target])
        pv=model.predict_proba(va[fcols])[:,1]
        bal=float(balanced_accuracy_score(va[target],(pv>=.5).astype(int)))
        try: auc=float(roc_auc_score(va[target],pv))
        except Exception: auc=None
        metrics[h]={"balanced_accuracy":bal,"auc":auc}
        model.fit(train[fcols],train[target])
        latest_df[f"probability_{h}d"]=model.predict_proba(latest_df[fcols])[:,1]

    rel=latest_df["rel20"].clip(-.25,.25).fillna(0)
    vz=latest_df["volume_z"].clip(-3,3).fillna(0)
    vol=latest_df["vol20"].clip(0,.12).fillna(.04)
    trend=latest_df["ema20"].clip(-.20,.20).fillna(0)
    ensemble=(.50*latest_df["probability_1d"]+.30*latest_df["probability_3d"]+.20*latest_df["probability_5d"])
    latest_df["probability"]=latest_df["probability_1d"]
    latest_df["score"]=100*(0.68*ensemble + 0.12*((rel+.25)/.5) + 0.08*((vz+3)/6) + 0.08*((trend+.20)/.4) + 0.04*(1-(vol/.12)))
    all_scores=latest_df.sort_values("score",ascending=False).reset_index(drop=True)
    top12=all_scores.head(12).copy().reset_index(drop=True)

    bret20=float(bench.close.pct_change(20).iloc[-1]) if len(bench)>21 else 0
    bret1=float(bench.close.pct_change(1).iloc[-1]) if len(bench)>1 else 0
    blast=float(bench.close.iloc[-1])
    bx=features(bench,None); bz=bx.copy()
    by=(bench.close.shift(-1)/bench.close-1>0).astype(int); bz["target"]=by; bz=bz.dropna()
    idx_prob=None; idx_bal=None
    try:
        cut=max(120,int(len(bz)*0.80)); itr=bz.iloc[:cut]; iva=bz.iloc[cut:]
        im=LGBMClassifier(n_estimators=240,learning_rate=.035,num_leaves=23,min_child_samples=35,
            subsample=.9,subsample_freq=1,colsample_bytree=.85,reg_alpha=.1,reg_lambda=.4,
            class_weight="balanced",random_state=7,n_jobs=2,verbosity=-1)
        icols=list(bx.columns); im.fit(itr[icols],itr.target)
        ip=im.predict_proba(iva[icols])[:,1]
        idx_bal=float(balanced_accuracy_score(iva.target,(ip>=.5).astype(int)))
        im.fit(bz[icols],bz.target)
        idx_prob=float(im.predict_proba(bx.dropna().iloc[[-1]][icols])[:,1][0])
    except Exception: pass
    regime="BULLISH" if bret20>.03 else "BEARISH" if bret20<-.03 else "NEUTRAL"
    meta={"auc":metrics[1]["auc"],"balanced_accuracy":metrics[1]["balanced_accuracy"],"universe_count":len(data),
          "market_regime":regime,"xu100_return20":bret20,"xu100_last":blast,"xu100_return1":bret1,
          "xu100_up_probability":idx_prob,"xu100_model_balanced_accuracy":idx_bal,
          "horizon_metrics":metrics}
    return top12,all_scores,meta

def settle_previous(latest_date):
    con=db(); rows=con.execute("SELECT * FROM picks WHERE settled=0 AND scan_date<?",(latest_date,)).fetchall()
    bysym={}
    for r in rows:
        sym=r["symbol"]
        if sym not in bysym:
            try: bysym[sym]=fetch_daily(sym,"6mo")
            except Exception: continue
        df=bysym[sym]
        nxt=df[df.date>r["scan_date"]]
        if nxt.empty: continue
        row=nxt.iloc[0]; nr=float(row.close/r["close"]-1)
        con.execute("UPDATE picks SET next_close=?,next_return=?,settled=1 WHERE scan_date=? AND rank=?",
                    (float(row.close),nr,r["scan_date"],r["rank"]))
    con.commit(); con.close()

def run_scan(force=False):
    global SCAN_RUNNING,LAST_SCAN
    with SCAN_LOCK:
        if SCAN_RUNNING: return
        SCAN_RUNNING=True
    try:
        picks,all_scores,meta=train_and_rank()
        scan_date=str(picks.date.iloc[0])
        settle_previous(scan_date)
        con=db()
        if force: con.execute("DELETE FROM picks WHERE scan_date=?",(scan_date,))
        con.execute("DELETE FROM universe_scores WHERE scan_date=?",(scan_date,))
        for i,row in picks.iterrows():
            con.execute("""INSERT OR REPLACE INTO picks(scan_date,rank,symbol,score,probability,probability_3d,probability_5d,close,rsi,rel20,volume_z,volatility)
                         VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (scan_date,i+1,row.symbol,float(row.score),float(row.probability_1d),float(row.probability_3d),float(row.probability_5d),float(row.close),
                         float(row.rsi_raw),float(row.rel20),float(row.volume_z),float(row.vol20)))
        for _,row in all_scores.iterrows():
            con.execute("""INSERT OR REPLACE INTO universe_scores(scan_date,symbol,score,probability_1d,probability_3d,probability_5d,close,day_return,rel20,volume_z,rsi)
                         VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                        (scan_date,row.symbol,float(row.score),float(row.probability_1d),float(row.probability_3d),float(row.probability_5d),
                         float(row.close),float(row.day_return),float(row.rel20),float(row.volume_z),float(row.rsi_raw)))
        for col in ("xu100_last","xu100_return1","xu100_up_probability","xu100_model_balanced_accuracy"):
            try: con.execute(f"ALTER TABLE scans ADD COLUMN {col} REAL")
            except Exception: pass
        con.execute("""INSERT OR REPLACE INTO scans(scan_date,created_at,model_auc,balanced_accuracy,universe_count,market_regime,xu100_return20,xu100_last,xu100_return1,xu100_up_probability,xu100_model_balanced_accuracy)
                     VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                    (scan_date,int(time.time()),meta["auc"],meta["balanced_accuracy"],meta["universe_count"],meta["market_regime"],meta["xu100_return20"],
                     meta["xu100_last"],meta["xu100_return1"],meta["xu100_up_probability"],meta["xu100_model_balanced_accuracy"]))
        con.commit(); con.close(); LAST_SCAN=scan_date
        print("VAST_SCAN_READY",scan_date,meta,flush=True)
    except Exception as e:
        print("VAST_SCAN_ERROR",type(e).__name__,str(e),flush=True)
    finally:
        SCAN_RUNNING=False

def scheduler_loop():
    while True:
        try:
            now=datetime.now(IST)
            con=db(); last=con.execute("SELECT scan_date FROM scans ORDER BY scan_date DESC LIMIT 1").fetchone(); con.close()
            today=now.date().isoformat()
            if now.weekday()<5 and now.hour>=18 and (not last or last["scan_date"]!=today):
                run_scan()
        except Exception as e: print("SCHEDULER_ERROR",e,flush=True)
        time.sleep(600)

def dashboard_payload():
    con=db(); scan=con.execute("SELECT * FROM scans ORDER BY scan_date DESC LIMIT 1").fetchone()
    if not scan:
        con.close()
        global SCAN_RUNNING
        if not SCAN_RUNNING: threading.Thread(target=run_scan,daemon=True).start()
        return {"ok":True,"status":"warming"}
    picks=[dict(r) for r in con.execute("SELECT * FROM picks WHERE scan_date=? ORDER BY rank",(scan["scan_date"],)).fetchall()]
    heatmap=[dict(r) for r in con.execute("SELECT * FROM universe_scores WHERE scan_date=? ORDER BY score DESC",(scan["scan_date"],)).fetchall()]
    hist=[]
    dates=[r["scan_date"] for r in con.execute("SELECT scan_date FROM scans ORDER BY scan_date DESC LIMIT 30").fetchall()]
    for d in dates:
        rs=[dict(x) for x in con.execute("SELECT * FROM picks WHERE scan_date=? ORDER BY rank",(d,)).fetchall()]
        settled=[x for x in rs if x["settled"]]
        avg=float(np.mean([x["next_return"] for x in settled])) if settled else None
        hit=float(np.mean([x["next_return"]>0 for x in settled])) if settled else None
        best=max([x["next_return"] for x in settled],default=None)
        worst=min([x["next_return"] for x in settled],default=None)
        hist.append({"date":d,"avg_return":avg,"hit_rate":hit,"count":len(settled),"best_return":best,"worst_return":worst})
    con.close()
    perf=[h for h in reversed(hist) if h["avg_return"] is not None]
    cum=1.0
    for h in perf:
        cum*=1+h["avg_return"]; h["cumulative_return"]=cum-1
    bt=BACKTEST_CACHE["data"]
    if bt is None and not BACKTEST_RUNNING:
        threading.Thread(target=refresh_backtest,daemon=True).start()
    if bt is None:
        bt={"status":"warming","points":[]}
    return {"ok":True,"status":"ready","scan":dict(scan),"picks":picks,"history":hist,"equity_curve":perf,"heatmap":heatmap,"backtest":bt}



def walk_forward_backtest(days=60,retrain_every=10):
    now=time.time()
    if BACKTEST_CACHE["data"] is not None and now-BACKTEST_CACHE["created_at"]<BACKTEST_TTL:
        return BACKTEST_CACHE["data"]
    bench=fetch_daily("XU100.IS","2y")
    data=load_universe()
    common_dates=sorted(set(bench.date))
    common_dates=common_dates[-(days+260):]
    results=[]
    model=None; fcols=None
    for step,test_date in enumerate(common_dates[-days:]):
        if model is None or step%retrain_every==0:
            frames=[]
            for sym,df in data.items():
                hist=df[df.date<test_date].copy()
                if len(hist)<240: continue
                X=features(hist,bench[bench.date<test_date])
                y=hist.close.shift(-1)/hist.close-1
                z=X.copy(); z["target"]=(y>0).astype(int); z["date"]=hist.date
                z=z.iloc[:-1].dropna()
                if len(z)>120:
                    fcols=list(X.columns); frames.append(z.tail(320))
            if not frames: continue
            train=pd.concat(frames,ignore_index=True).dropna()
            model=LGBMClassifier(n_estimators=240,learning_rate=.035,num_leaves=27,min_child_samples=60,
                subsample=.85,subsample_freq=1,colsample_bytree=.82,reg_alpha=.15,reg_lambda=.5,
                class_weight="balanced",random_state=77,n_jobs=2,verbosity=-1)
            model.fit(train[fcols],train.target)

        day_rows=[]
        for sym,df in data.items():
            hist=df[df.date<=test_date].copy()
            nxt=df[df.date>test_date].head(1)
            if len(hist)<240 or nxt.empty: continue
            X=features(hist,bench[bench.date<=test_date])
            last=X.iloc[[-1]]
            if last.isna().any(axis=None): continue
            prob=float(model.predict_proba(last[fcols])[:,1][0])
            rel=float(last["rel20"].iloc[0]); vz=float(last["volume_z"].iloc[0]); vol=float(last["vol20"].iloc[0]); trend=float(last["ema20"].iloc[0])
            score=100*(0.68*prob+0.12*((max(-.25,min(.25,rel))+.25)/.5)+0.08*((max(-3,min(3,vz))+3)/6)+0.08*((max(-.20,min(.20,trend))+.20)/.4)+0.04*(1-(max(0,min(.12,vol))/.12)))
            ret=float(nxt.close.iloc[0]/hist.close.iloc[-1]-1)
            day_rows.append((score,ret))
        if len(day_rows)<20: continue
        day_rows.sort(reverse=True,key=lambda x:x[0])
        vast=float(np.mean([r[1] for r in day_rows[:12]]))
        bcur=bench[bench.date<=test_date]
        bnxt=bench[bench.date>test_date].head(1)
        if bcur.empty or bnxt.empty: continue
        bret=float(bnxt.close.iloc[0]/bcur.close.iloc[-1]-1)
        results.append({"date":test_date,"vast_return":vast,"bist100_return":bret,"excess_return":vast-bret})
    cv=1.0; cb=1.0; peak=1.0; maxdd=0.0
    hit=[]
    for r in results:
        cv*=1+r["vast_return"]; cb*=1+r["bist100_return"]; peak=max(peak,cv); maxdd=min(maxdd,cv/peak-1)
        r["vast_cumulative"]=cv-1; r["bist100_cumulative"]=cb-1
        hit.append(r["vast_return"]>0)
    payload={"points":results,"days":len(results),
             "vast_total_return":cv-1,"bist100_total_return":cb-1,"excess_total_return":(cv-1)-(cb-1),
             "hit_rate":float(np.mean(hit)) if hit else None,"max_drawdown":maxdd,
             "note":"Mevcut BIST100 evreniyle walk-forward simülasyon; tarihsel endeks üyeliği henüz uygulanmadığı için survivorship bias içerebilir."}
    BACKTEST_CACHE["data"]=payload; BACKTEST_CACHE["created_at"]=time.time()
    return payload


def refresh_backtest():
    global BACKTEST_RUNNING
    with BACKTEST_LOCK:
        if BACKTEST_RUNNING: return
        BACKTEST_RUNNING=True
    try:
        data=walk_forward_backtest()
        print("BACKTEST_READY",{"days":data.get("days"),"vast":data.get("vast_total_return"),"bist":data.get("bist100_total_return"),"excess":data.get("excess_total_return")},flush=True)
    except Exception as e:
        print("BACKTEST_ERROR",type(e).__name__,str(e),flush=True)
    finally:
        BACKTEST_RUNNING=False

def stock_detail_payload(symbol):
    symbol=symbol.upper()
    if symbol not in UNIVERSE:
        raise ValueError("Desteklenmeyen hisse")
    df=fetch_daily(symbol,"1y")
    bench=fetch_daily("XU100.IS","1y")
    X=features(df,bench)
    rr=rsi(df.close,14)
    con=db()
    pick=con.execute("SELECT * FROM picks WHERE symbol=? ORDER BY scan_date DESC LIMIT 1",(symbol,)).fetchone()
    con.close()
    latest=X.iloc[-1]
    reasons=[]
    if float(latest.get("rel20",0))>0.03:
        reasons.append("BIST100'e göre güçlü 20 günlük relatif performans")
    elif float(latest.get("rel20",0))<0:
        reasons.append("Relatif güç zayıf; model diğer faktörlerle destek buluyor")
    if float(latest.get("volume_z",0))>1:
        reasons.append("Hacim son 20 güne göre belirgin şekilde yüksek")
    if float(latest.get("ema20",0))>0 and float(latest.get("ma20_50",0))>0:
        reasons.append("Fiyat kısa ve orta vadeli trendin üzerinde")
    if 50 <= float(rr.iloc[-1]) <= 70:
        reasons.append("RSI pozitif bölgede ancak aşırı alımda değil")
    if float(latest.get("breakout20",0))>-0.03:
        reasons.append("20 günlük zirve bölgesine yakın işlem görüyor")
    if not reasons:
        reasons.append("VaST skoru çoklu teknik ve relatif güç faktörlerinin birleşiminden geliyor")
    candles=df.tail(90).copy()
    candles["rsi14"]=rr.tail(90).values
    rows=[]
    for r in candles.itertuples():
        rows.append({"time":int(r.time),"date":r.date,"open":float(r.open),"high":float(r.high),"low":float(r.low),
                     "close":float(r.close),"volume":float(r.volume),"rsi14":float(r.rsi14)})
    components={
        "model_probability": float(pick["probability"]) if pick else None,
        "relative_strength_20d": float(latest.get("rel20",0)),
        "volume_z": float(latest.get("volume_z",0)),
        "trend_ema20": float(latest.get("ema20",0)),
        "trend_ma20_50": float(latest.get("ma20_50",0)),
        "volatility_20d": float(latest.get("vol20",0)),
        "rsi14": float(rr.iloc[-1])
    }
    return {
        "ok":True,"symbol":symbol,"last_close":float(df.close.iloc[-1]),
        "day_return":float(df.close.pct_change().iloc[-1]),
        "vast_score":float(pick["score"]) if pick else None,
        "probability":float(pick["probability"]) if pick else None,
        "probability_3d":float(pick["probability_3d"]) if pick and pick["probability_3d"] is not None else None,
        "probability_5d":float(pick["probability_5d"]) if pick and pick["probability_5d"] is not None else None,
        "reasons":reasons,"components":components,"candles":rows
    }

@app.on_event("startup")
def startup():
    threading.Thread(target=run_scan,daemon=True).start()
    threading.Thread(target=refresh_backtest,daemon=True).start()
    threading.Thread(target=scheduler_loop,daemon=True).start()

@app.get("/")
def home(): return FileResponse(ROOT/"bist_index.html")

@app.get("/api/dashboard")
def dashboard(): return dashboard_payload()

@app.post("/api/scan")
def rescan():
    if not SCAN_RUNNING: threading.Thread(target=run_scan,args=(True,),daemon=True).start()
    return {"ok":True,"status":"started"}

@app.get("/api/stock/{symbol}")
def stock_detail(symbol:str):
    try: return stock_detail_payload(symbol)
    except Exception as e: return {"ok":False,"error":f"{type(e).__name__}: {e}"}

@app.get("/api/health")
def health(): return {"ok":True,"service":"BIST VaST RADAR","scan_running":SCAN_RUNNING,"last_scan":LAST_SCAN,"universe_size":len(UNIVERSE)}
