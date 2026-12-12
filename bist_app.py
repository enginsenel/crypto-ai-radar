from __future__ import annotations

import json, sqlite3, threading, time, re, os
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI
from fastapi.responses import FileResponse
from lightgbm import LGBMClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from bist_vast import evaluate, fit_rankers, model_panel, portfolio_market_data, rank, regime

ROOT=Path(__file__).resolve().parent
DB_PATH=Path(os.getenv("BIST_DB_PATH","/data/bist_vast.db"))
IST=ZoneInfo("Europe/Istanbul")
YAHOO="https://query1.finance.yahoo.com/v8/finance/chart"
app=FastAPI(title="BIST VaST RADAR",version="2.0.0")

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
BACKTEST_ERROR=None
FOREIGN_CACHE={"data":None,"created_at":0}
FOREIGN_TTL=6*60*60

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
    con.execute("""CREATE TABLE IF NOT EXISTS vast2_backtest (
      id INTEGER PRIMARY KEY CHECK(id=1), signal_date TEXT NOT NULL, payload TEXT NOT NULL)""")
    con.execute("""CREATE TABLE IF NOT EXISTS vast_portfolio_market (
      id INTEGER PRIMARY KEY CHECK(id=1), signal_date TEXT NOT NULL, payload TEXT NOT NULL)""")
    pick_columns={row["name"] for row in con.execute("PRAGMA table_info(picks)")}
    for col in ("probability_3d","probability_5d"):
        if col not in pick_columns:
            try: con.execute(f"ALTER TABLE picks ADD COLUMN {col} REAL")
            except sqlite3.OperationalError as exc:
                if "duplicate column" not in str(exc): raise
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
            raw_close=float(q["close"][i])
            if not all(np.isfinite([close,open_,high,low,raw_close])) or min(close,open_,high,low,raw_close)<=0: continue
            factor=close/raw_close
            open_,high,low=open_*factor,high*factor,low*factor
            rows.append({"time":int(t),"date":datetime.fromtimestamp(t,IST).date().isoformat(),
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
                if len(d)>=61: out[s]=d
            except Exception: pass
    return out

def completed_benchmark(bench, now):
    today=now.date().isoformat()
    if now.hour*60+now.minute<18*60+15:
        bench=bench[bench.date<today]
    return bench.reset_index(drop=True)


def train_and_rank():
    bench=completed_benchmark(fetch_daily("XU100.IS"),datetime.now(IST))
    if len(bench)<151:
        raise RuntimeError("Yeterli BIST100 geçmişi alınamadı")
    data=load_universe()
    if not data:
        raise RuntimeError("Yeterli BIST hisse verisi alınamadı")
    panel,columns=model_panel(data,bench,features)
    as_of=len(bench)-1
    latest=panel[panel.session==as_of]
    if len(latest)<12:
        raise RuntimeError("Son tamamlanmış seansta 12 geçerli aday bulunamadı")
    rankers=fit_rankers(panel,columns,as_of)
    all_scores=rank(latest,columns,rankers).reset_index(drop=True)
    top12=all_scores.head(12).copy()

    bret20=float(bench.close.pct_change(20).iloc[-1]) if len(bench)>21 else 0
    bret1=float(bench.close.pct_change(1).iloc[-1]) if len(bench)>1 else 0
    blast=float(bench.close.iloc[-1])
    bx=features(bench,None); bz=bx.copy()
    idx_return=bench.close.shift(-1)/bench.close-1
    bz["target"]=(idx_return>0).where(idx_return.notna())
    bz=bz.dropna()
    bz["target"]=bz.target.astype(int)
    idx_prob=None; idx_bal=None
    try:
        cut=max(120,int(len(bz)*0.80)); itr=bz.iloc[:cut-1]; iva=bz.iloc[cut:]
        im=LGBMClassifier(n_estimators=240,learning_rate=.035,num_leaves=23,min_child_samples=35,
            subsample=.9,subsample_freq=1,colsample_bytree=.85,reg_alpha=.1,reg_lambda=.4,
            class_weight="balanced",random_state=7,n_jobs=2,verbosity=-1)
        icols=list(bx.columns); im.fit(itr[icols],itr.target)
        ip=im.predict_proba(iva[icols])[:,1]
        idx_bal=float(balanced_accuracy_score(iva.target,(ip>=.5).astype(int)))
        im.fit(bz[icols],bz.target)
        idx_prob=float(im.predict_proba(bx.dropna().iloc[[-1]][icols])[:,1][0])
    except Exception: pass
    meta={"universe_count":len(latest),"market_regime":regime(bret20),
          "xu100_return20":bret20,"xu100_last":blast,"xu100_return1":bret1,
          "xu100_up_probability":idx_prob,"xu100_model_balanced_accuracy":idx_bal}
    context=(panel,columns,bench,rankers)
    return top12,all_scores,meta,context,portfolio_market_data(data,bench)


def update_backtest(scan_date, context, force):
    global BACKTEST_ERROR
    panel,columns,bench,rankers=context
    with closing(db()) as con:
        cached=con.execute("SELECT payload FROM vast2_backtest WHERE signal_date=?",(scan_date,)).fetchone()
    if cached and not force:
        report=json.loads(cached["payload"])
    else:
        report=evaluate(panel,columns,bench)
        report["signal_date"]=scan_date
        report["eligible_symbols"]=len(UNIVERSE)
        report["history_symbols"]=int(panel.symbol.nunique())
    report["latest_symbols"]=int((panel.session==len(bench)-1).sum())
    report["model_health"]["active_baseline_weights"]={h:weight for h,(_,weight) in rankers.items()}
    model=report["model_health"]["out_of_sample"]["VaST"]
    with closing(db()) as con, con:
        con.execute("INSERT OR REPLACE INTO vast2_backtest VALUES(1,?,?)",
                    (scan_date,json.dumps(report,allow_nan=False)))
        con.execute("UPDATE scans SET model_auc=?,balanced_accuracy=? WHERE scan_date=?",
                    (model["auc"],model["balanced_accuracy"],scan_date))
    BACKTEST_ERROR=None
    print("VAST_BACKTEST_READY",scan_date,report["sessions"],len(report["folds"]),flush=True)


def backtest_payload():
    con=db()
    try:
        snapshot=con.execute("SELECT payload FROM vast2_backtest WHERE id=1").fetchone()
        latest=con.execute("SELECT MAX(scan_date) FROM scans").fetchone()[0]
    finally:
        con.close()
    report=json.loads(snapshot["payload"]) if snapshot else None
    status="warming"
    if report:
        status="ready" if report["signal_date"]==latest and not BACKTEST_ERROR else "stale"
    elif BACKTEST_ERROR:
        status="unavailable"
    return {"status":status,"refreshing":SCAN_RUNNING,"report":report}


def portfolio_market_payload():
    with closing(db()) as con:
        row=con.execute("SELECT payload FROM vast_portfolio_market WHERE id=1").fetchone()
    if row is None:
        return {"status":"unavailable" if BACKTEST_ERROR and not SCAN_RUNNING else "warming"}
    return {"status":"ready","market":json.loads(row["payload"])}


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
    global SCAN_RUNNING,LAST_SCAN,BACKTEST_ERROR
    with SCAN_LOCK:
        if SCAN_RUNNING: return
        SCAN_RUNNING=True
    try:
        picks,all_scores,meta,context,market=train_and_rank()
        scan_date=str(picks.date.iloc[0])
        market=json.dumps(market,allow_nan=False,separators=(",",":"))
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
                    (scan_date,int(time.time()),None,None,meta["universe_count"],meta["market_regime"],meta["xu100_return20"],
                     meta["xu100_last"],meta["xu100_return1"],meta["xu100_up_probability"],meta["xu100_model_balanced_accuracy"]))
        con.execute("INSERT OR REPLACE INTO vast_portfolio_market VALUES(1,?,?)",(scan_date,market))
        con.commit(); con.close(); LAST_SCAN=scan_date
        print("VAST_SCAN_READY",scan_date,meta,flush=True)
        update_backtest(scan_date,context,force)
    except Exception as e:
        BACKTEST_ERROR=True
        print("VAST_SCAN_ERROR",type(e).__name__,str(e),flush=True)
    finally:
        SCAN_RUNNING=False

def scheduler_loop():
    while True:
        try:
            now=datetime.now(IST)
            con=db(); last=con.execute("SELECT scan_date FROM scans ORDER BY scan_date DESC LIMIT 1").fetchone(); con.close()
            today=now.date().isoformat()
            if now.weekday()<5 and now.hour*60+now.minute>=18*60+15 and (
                not last or last["scan_date"]!=today or BACKTEST_ERROR
            ):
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
        best_row=max(settled,key=lambda x:x["next_return"]) if settled else None
        worst_row=min(settled,key=lambda x:x["next_return"]) if settled else None
        best=best_row["next_return"] if best_row else None
        worst=worst_row["next_return"] if worst_row else None
        top1=next((x for x in settled if x["rank"]==1),None)
        hist.append({"date":d,"avg_return":avg,"hit_rate":hit,"count":len(settled),
                     "best_return":best,"best_symbol":best_row["symbol"] if best_row else None,
                     "worst_return":worst,"worst_symbol":worst_row["symbol"] if worst_row else None,
                     "top1_symbol":top1["symbol"] if top1 else None,
                     "top1_return":top1["next_return"] if top1 else None})
    con.close()
    perf=[h for h in reversed(hist) if h["avg_return"] is not None]
    cum=1.0
    for h in perf:
        cum*=1+h["avg_return"]; h["cumulative_return"]=cum-1
    top1_rows=[h for h in reversed(hist) if h["top1_return"] is not None]
    top1_value=100000.0
    top1_curve=[]
    top1_wins=0
    for h in top1_rows:
        top1_value*=1+h["top1_return"]
        if h["top1_return"]>0: top1_wins+=1
        top1_curve.append({"date":h["date"],"symbol":h["top1_symbol"],"return":h["top1_return"],"value":top1_value})
    top1_portfolio={
        "initial_value":100000.0,
        "current_value":top1_value,
        "total_return":top1_value/100000.0-1,
        "trades":len(top1_rows),
        "wins":top1_wins,
        "win_rate":(top1_wins/len(top1_rows)) if top1_rows else None,
        "last_symbol":top1_rows[-1]["top1_symbol"] if top1_rows else None,
        "last_return":top1_rows[-1]["top1_return"] if top1_rows else None,
        "curve":top1_curve,
        "method":"close_to_next_close_compounded",
        "costs_included":False
    }
    return {"ok":True,"status":"ready","scan":dict(scan),"picks":picks,"history":hist,"equity_curve":perf,
            "top1_portfolio":top1_portfolio,"heatmap":heatmap}



def foreign_flow_payload():
    now=time.time()
    if FOREIGN_CACHE["data"] is not None and now-FOREIGN_CACHE["created_at"]<FOREIGN_TTL:
        return FOREIGN_CACHE["data"]
    payload={"ok":False,"source":"MKK/VAP","foreign_ratio":None,"domestic_ratio":None,"data_date":None,
             "stock_level_status":"restricted","note":"Hisse bazlı saklama analizi MKK/VAP üzerinde iframe/CAPTCHA katmanında ve 10 iş günü gecikmeli yayımlanıyor."}
    try:
        r=requests.get("https://www.vap.org.tr/",timeout=12,headers={"User-Agent":"Mozilla/5.0"})
        r.raise_for_status()
        text=re.sub(r"\s+"," ",re.sub(r"<[^>]+>"," ",r.text))
        date_match=re.search(r"(\d{2}\.\d{2}\.\d{4})",text)
        own=re.search(r"PAY SENED[İI] SAH[İI]PL[İI]K ORANI.*?YERL[İI]\s*%?\s*([0-9]+[\.,][0-9]+).*?YABANCI\s*%?\s*([0-9]+[\.,][0-9]+)",text,re.I)
        if not own:
            own=re.search(r"YERL[İI]\s*%?\s*([0-9]+[\.,][0-9]+).*?YABANCI\s*%?\s*([0-9]+[\.,][0-9]+)",text,re.I)
        if own:
            domestic=float(own.group(1).replace(",","."))
            foreign=float(own.group(2).replace(",","."))
            payload.update({"ok":True,"foreign_ratio":foreign/100.0,"domestic_ratio":domestic/100.0,
                            "data_date":date_match.group(1) if date_match else None})
    except Exception as e:
        payload["error"]=f"{type(e).__name__}: {e}"
    FOREIGN_CACHE["data"]=payload; FOREIGN_CACHE["created_at"]=time.time()
    return payload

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
    threading.Thread(target=scheduler_loop,daemon=True).start()

@app.get("/")
def home(): return FileResponse(ROOT/"bist_index.html")

@app.get("/api/dashboard")
def dashboard(): return dashboard_payload()

@app.get("/api/backtest")
def backtest(): return backtest_payload()

@app.get("/api/portfolio-market")
def portfolio_market(): return portfolio_market_payload()

@app.get("/portfolio.js",include_in_schema=False)
def portfolio_script(): return FileResponse(ROOT/"bist_portfolio.js",media_type="text/javascript")

@app.post("/api/scan")
def rescan():
    if not SCAN_RUNNING: threading.Thread(target=run_scan,args=(True,),daemon=True).start()
    return {"ok":True,"status":"started"}

@app.get("/api/stock/{symbol}")
def stock_detail(symbol:str):
    try: return stock_detail_payload(symbol)
    except Exception as e: return {"ok":False,"error":f"{type(e).__name__}: {e}"}

@app.get("/api/foreign-flow")
def foreign_flow(): return foreign_flow_payload()


@app.get("/api/health")
def health(): return {"ok":True,"service":"BIST VaST RADAR","scan_running":SCAN_RUNNING,"last_scan":LAST_SCAN,"universe_size":len(UNIVERSE)}
