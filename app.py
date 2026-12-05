from __future__ import annotations

import os, sqlite3, time, threading
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, precision_score

ROOT=Path(__file__).resolve().parent
DB_PATH=ROOT/"radar.db"
BINANCE_BASE=os.getenv("BINANCE_BASE","https://api.binance.com")
BYBIT_BASE=os.getenv("BYBIT_BASE","https://api.bybit.com")
SUPPORTED={"BTCUSDT","ETHUSDT","SUIUSDT","TAOUSDT","FETUSDT"}
HORIZONS={"15m":1,"1h":4,"4h":16}
MODEL_CACHE:dict[tuple[str,str],dict[str,Any]]={}
MODEL_TTL=6*60*60
KLINE_CACHE:dict[str,dict[str,Any]]={}
KLINE_TTL=60
RESPONSE_CACHE:dict[tuple[str,str],dict[str,Any]]={}
RESPONSE_TTL=30
TRAINING:set[tuple[str,str]]=set()
TRAINING_LOCK=threading.Lock()
app=FastAPI(title="Crypto AI Radar",version="0.3.1")

def db():
    con=sqlite3.connect(DB_PATH); con.row_factory=sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS predictions (
      id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL, horizon TEXT NOT NULL,
      candle_time INTEGER NOT NULL, created_at INTEGER NOT NULL, price REAL NOT NULL,
      bull REAL NOT NULL, neutral REAL NOT NULL, bear REAL NOT NULL, target REAL NOT NULL,
      model_accuracy REAL, outcome_price REAL, outcome_class TEXT, correct INTEGER,
      UNIQUE(symbol,horizon,candle_time))""")
    con.commit(); return con

def fetch_klines(symbol,limit=30000):
    errors=[]
    # Primary provider: Bybit public V5. Paginates backwards in batches of 1000.
    for category in ("linear","spot"):
        try:
            frames=[]; end_ms=None; remaining=max(1000,int(limit))
            while remaining>0:
                batch=min(1000,remaining)
                params={"category":category,"symbol":symbol,"interval":"15","limit":batch}
                if end_ms is not None: params["end"]=end_ms
                r=requests.get(f"{BYBIT_BASE}/v5/market/kline",params=params,timeout=15)
                r.raise_for_status(); payload=r.json()
                if payload.get("retCode")!=0:
                    raise RuntimeError(payload.get("retMsg") or "Bybit API error")
                raw=payload.get("result",{}).get("list",[])
                if not raw: break
                page=pd.DataFrame([{"time":int(int(x[0])//1000),"open":float(x[1]),"high":float(x[2]),"low":float(x[3]),"close":float(x[4]),"volume":float(x[5])} for x in raw])
                frames.append(page)
                oldest_ms=min(int(x[0]) for x in raw)
                end_ms=oldest_ms-1
                remaining-=len(raw)
                if len(raw)<batch: break
            if not frames: raise RuntimeError("bos veri")
            df=pd.concat(frames,ignore_index=True).drop_duplicates("time").sort_values("time").reset_index(drop=True)
            df.attrs["source"]=f"Bybit {category.title()} REST"
            return df.tail(limit)
        except Exception as e:
            errors.append(f"Bybit {category}: {type(e).__name__}: {e}")

    # Binance fallback (single page, mostly for local environments).
    try:
        r=requests.get(f"{BINANCE_BASE}/api/v3/klines",params={"symbol":symbol,"interval":"15m","limit":1000},timeout=12)
        r.raise_for_status(); raw=r.json()
        if not isinstance(raw,list) or not raw: raise RuntimeError("bos veri")
        df=pd.DataFrame([{"time":int(x[0]//1000),"open":float(x[1]),"high":float(x[2]),"low":float(x[3]),"close":float(x[4]),"volume":float(x[5])} for x in raw])
        df.attrs["source"]="Binance Spot REST"
        return df
    except Exception as e:
        errors.append(f"Binance: {type(e).__name__}: {e}")
    raise RuntimeError(" | ".join(errors))


def cached_klines(symbol,limit):
    now=time.time()
    cached=KLINE_CACHE.get(symbol)
    if cached and now-cached["fetched_at"]<KLINE_TTL and len(cached["df"])>=limit:
        df=cached["df"].tail(limit).copy()
        df.attrs["source"]=cached["source"]+" (cache)"
        return df
    df=fetch_klines(symbol,limit)
    source=df.attrs.get("source","Market REST")
    existing=KLINE_CACHE.get(symbol)
    if existing and len(existing["df"])>len(df):
        merged=pd.concat([existing["df"],df],ignore_index=True).drop_duplicates("time").sort_values("time").reset_index(drop=True)
        merged.attrs["source"]=source
        KLINE_CACHE[symbol]={"df":merged,"fetched_at":now,"source":source}
        return merged.tail(limit).copy()
    KLINE_CACHE[symbol]={"df":df.copy(),"fetched_at":now,"source":source}
    return df

def model_is_fresh(symbol,horizon):
    cached=MODEL_CACHE.get((symbol,horizon))
    return bool(cached and time.time()-cached["trained_at"]<MODEL_TTL)

def start_background_training(symbol,horizon):
    key=(symbol,horizon)
    with TRAINING_LOCK:
        if model_is_fresh(symbol,horizon) or key in TRAINING:
            return
        TRAINING.add(key)
    def worker():
        try:
            df=cached_klines(symbol,30000)
            model=train_model(symbol,horizon,df)
            print("MODEL_READY",symbol,horizon,{
                "samples":model["samples"],
                "balanced_accuracy":round(model["balanced_accuracy"],4)
            },flush=True)
        except Exception as e:
            print(f"MODEL_TRAIN_ERROR {symbol} {horizon} {type(e).__name__}: {e}",flush=True)
        finally:
            with TRAINING_LOCK:
                TRAINING.discard(key)
    threading.Thread(target=worker,daemon=True).start()


def rsi(s,n=14):
    d=s.diff(); up=d.clip(lower=0).rolling(n).mean(); down=(-d.clip(upper=0)).rolling(n).mean()
    return (100-(100/(1+up/down.replace(0,np.nan)))).fillna(50)

def feature_frame(df):
    x=pd.DataFrame(index=df.index); c=df["close"]; v=df["volume"]
    ret=c.pct_change()
    for n in (1,2,4,8,16,32):
        x[f"ret{n}"]=c.pct_change(n)
    for n in (5,9,21,50,100,200):
        ema=c.ewm(span=n,adjust=False).mean()
        x[f"ema{n}_dist"]=c/ema-1
    for n in (7,14,28):
        x[f"rsi{n}"]=(rsi(c,n)-50)/50
    prev=c.shift(1)
    tr=pd.concat([(df["high"]-df["low"]).abs(),(df["high"]-prev).abs(),(df["low"]-prev).abs()],axis=1).max(axis=1)
    atr14=tr.rolling(14).mean()
    x["atr14_pct"]=atr14/c
    mid=c.rolling(20).mean(); sd=c.rolling(20).std()
    x["bb_z"]=(c-mid)/sd
    x["bb_width"]=(4*sd)/mid
    for n in (10,20,50):
        x[f"vol{n}"]=ret.rolling(n).std()
    x["range_pct"]=(df["high"]-df["low"])/c
    x["body_pct"]=(df["close"]-df["open"])/df["open"]
    hi_body=pd.concat([df["open"],df["close"]],axis=1).max(axis=1)
    lo_body=pd.concat([df["open"],df["close"]],axis=1).min(axis=1)
    x["upper_wick"]=(df["high"]-hi_body)/c
    x["lower_wick"]=(lo_body-df["low"])/c
    for n in (20,50):
        x[f"vol_z{n}"]=(v-v.rolling(n).mean())/v.rolling(n).std()
    x["volume_chg1"]=v.pct_change().clip(-5,5)
    x["volume_chg4"]=v.pct_change(4).clip(-5,5)
    x["close_pos"]=(c-df["low"])/(df["high"]-df["low"]).replace(0,np.nan)
    x["trend_21_50"]=c.ewm(span=21,adjust=False).mean()/c.ewm(span=50,adjust=False).mean()-1
    x["trend_50_200"]=c.ewm(span=50,adjust=False).mean()/c.ewm(span=200,adjust=False).mean()-1
    hour=pd.to_datetime(df["time"],unit="s",utc=True).dt.hour
    x["hour_sin"]=np.sin(2*np.pi*hour/24); x["hour_cos"]=np.cos(2*np.pi*hour/24)
    return x.replace([np.inf,-np.inf],np.nan)

def class_labels(df,steps):
    future=df["close"].shift(-steps)/df["close"]-1
    realized=df["close"].pct_change().rolling(96,min_periods=32).std()
    floor={1:.0010,4:.0020,16:.0040}[steps]
    threshold=np.maximum(floor, realized*np.sqrt(steps)*0.70)
    y=pd.Series("neutral",index=df.index,dtype="object")
    y[future>threshold]="bull"; y[future<-threshold]="bear"
    return y,future,threshold

def make_model():
    return LGBMClassifier(
        objective="multiclass", n_estimators=260, learning_rate=0.035,
        num_leaves=31, max_depth=-1, min_child_samples=80,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.82,
        reg_alpha=0.15, reg_lambda=0.60, random_state=42,
        n_jobs=2, verbosity=-1
    )

def sqrt_class_weights(y):
    counts=y.value_counts()
    n=len(y); k=max(1,len(counts))
    mapping={cls:float(np.sqrt(n/(k*cnt))) for cls,cnt in counts.items()}
    return y.map(mapping).astype(float).values

def train_model(symbol,horizon,df):
    steps=HORIZONS[horizon]; X=feature_frame(df); y,future,threshold=class_labels(df,steps)
    data=X.copy(); data["y"]=y; data["future_ret"]=future; data["threshold"]=threshold; data=data.dropna()
    if len(data)<3000 or data["y"].nunique()<3: raise RuntimeError(f"Model egitimi icin yeterli veri yok: {len(data)}")
    cols=list(X.columns)
    n=len(data); start=int(n*0.70); block=max(300,(n-start)//3)

    # Compare an unweighted baseline with moderate sqrt-inverse-frequency weighting.
    candidates={}
    for mode in ("plain","sqrt_balanced"):
        all_true=[]; all_pred=[]; all_conf=[]; all_proba=[]; wf_classes=None
        for i in range(3):
            v0=start+i*block; v1=n if i==2 else min(n,v0+block)
            if v0<2000 or v1<=v0: continue
            train=data.iloc[:v0]; valid=data.iloc[v0:v1]
            m=make_model()
            if mode=="sqrt_balanced":
                m.fit(train[cols],train["y"],sample_weight=sqrt_class_weights(train["y"]))
            else:
                m.fit(train[cols],train["y"])
            proba=m.predict_proba(valid[cols]); pred=m.classes_[np.argmax(proba,axis=1)]
            conf=np.max(proba,axis=1); wf_classes=list(m.classes_)
            all_true.extend(valid["y"].tolist()); all_pred.extend(pred.tolist())
            all_conf.extend(conf.tolist()); all_proba.extend(proba.tolist())
        if not all_true: continue
        yt=np.array(all_true); yp=np.array(all_pred); cf=np.array(all_conf); pp=np.array(all_proba)
        acc=float(accuracy_score(yt,yp))
        bal=float(balanced_accuracy_score(yt,yp))
        high=cf>=0.60
        high_acc=float(accuracy_score(yt[high],yp[high])) if high.sum()>=20 else None
        directional=yp!="neutral"
        dir_acc=float(accuracy_score(yt[directional],yp[directional])) if directional.sum()>=20 else None
        high_dir=directional & high
        high_dir_acc=float(accuracy_score(yt[high_dir],yp[high_dir])) if high_dir.sum()>=20 else None
        precision={cls:float(precision_score(yt,yp,labels=[cls],average="macro",zero_division=0)) for cls in ("bull","bear","neutral")}
        recall={}
        for cls in ("bull","bear","neutral"):
            mask=yt==cls
            recall[cls]=float((yp[mask]==cls).mean()) if mask.any() else 0.0
        try: ll=float(log_loss(yt,pp,labels=wf_classes))
        except Exception: ll=None
        class_dist={cls:float((yt==cls).mean()) for cls in ("bull","bear","neutral")}
        candidates[mode]={
            "accuracy":acc,"balanced_accuracy":bal,"high_conf_accuracy":high_acc,
            "high_conf_count":int(high.sum()),"directional_accuracy":dir_acc,
            "directional_count":int(directional.sum()),"high_directional_accuracy":high_dir_acc,
            "high_directional_count":int(high_dir.sum()),"log_loss":ll,
            "precision":precision,"recall":recall,"class_distribution":class_dist
        }

    if not candidates: raise RuntimeError("Walk-forward validation olusturulamadi")
    # Select by balanced accuracy so a dominant Neutral class cannot win by itself.
    selected=max(candidates,key=lambda k:candidates[k]["balanced_accuracy"])
    metrics=candidates[selected]

    model=make_model()
    if selected=="sqrt_balanced":
        model.fit(data[cols],data["y"],sample_weight=sqrt_class_weights(data["y"]))
    else:
        model.fit(data[cols],data["y"])

    result={"pipe":model,"features":cols,"trained_at":time.time(),"selected_mode":selected,
      **metrics,"candidate_scores":{k:{"accuracy":v["accuracy"],"balanced_accuracy":v["balanced_accuracy"],
      "directional_accuracy":v["directional_accuracy"],"high_directional_accuracy":v["high_directional_accuracy"]}
      for k,v in candidates.items()},
      "class_returns":data.groupby("y")["future_ret"].median().to_dict(),
      "samples":int(len(data)),"raw_candles":int(len(df)),"feature_count":len(cols)}
    MODEL_CACHE[(symbol,horizon)]=result; return result

def get_model(symbol,horizon,df):
    cached=MODEL_CACHE.get((symbol,horizon))
    return cached if cached and time.time()-cached["trained_at"]<MODEL_TTL else train_model(symbol,horizon,df)

def infer(symbol,horizon,df):
    model=get_model(symbol,horizon,df); X=feature_frame(df); row=X.dropna().iloc[[-1]][model["features"]]
    probs=model["pipe"].predict_proba(row)[0]; classes=list(model["pipe"].classes_)
    p={k:float(v) for k,v in zip(classes,probs)}
    for k in ("bull","neutral","bear"): p.setdefault(k,0.0)
    price=float(df["close"].iloc[-1]); expected=sum(p[k]*float(model["class_returns"].get(k,0)) for k in p)
    direction=max(("bull","neutral","bear"),key=lambda k:p[k])
    return {"probabilities":p,"direction":direction,"confidence":p[direction],"target":price*(1+expected),"price":price,
      "model":{"type":"LightGBM walk-forward v0.3","accuracy":model["accuracy"],
      "balanced_accuracy":model["balanced_accuracy"],"high_conf_accuracy":model["high_conf_accuracy"],
      "high_conf_count":model["high_conf_count"],"directional_accuracy":model["directional_accuracy"],
      "directional_count":model["directional_count"],"high_directional_accuracy":model["high_directional_accuracy"],
      "high_directional_count":model["high_directional_count"],"log_loss":model["log_loss"],
      "precision":model["precision"],"recall":model["recall"],"class_distribution":model["class_distribution"],
      "selected_mode":model["selected_mode"],"candidate_scores":model["candidate_scores"],
      "samples":model["samples"],"raw_candles":model["raw_candles"],"feature_count":model["feature_count"],
      "trained_at":int(model["trained_at"])}}

def save_prediction(symbol,horizon,candle_time,pred):
    con=db(); p=pred["probabilities"]
    con.execute("""INSERT OR IGNORE INTO predictions
      (symbol,horizon,candle_time,created_at,price,bull,neutral,bear,target,model_accuracy)
      VALUES (?,?,?,?,?,?,?,?,?,?)""",(symbol,horizon,candle_time,int(time.time()),pred["price"],p["bull"],p["neutral"],p["bear"],pred["target"],pred["model"]["accuracy"]))
    con.commit(); con.close()

def evaluate_due(symbol,horizon,df):
    con=db(); steps=HORIZONS[horizon]; due=con.execute("SELECT * FROM predictions WHERE symbol=? AND horizon=? AND correct IS NULL",(symbol,horizon)).fetchall()
    price_by_time={int(r.time):float(r.close) for r in df.itertuples()}; times=sorted(price_by_time)
    for row in due:
        eligible=[t for t in times if t>=int(row["candle_time"])+steps*900]
        if not eligible: continue
        outcome=price_by_time[eligible[0]]; ret=outcome/float(row["price"])-1; threshold={1:.0015,4:.003,16:.006}[steps]
        actual="bull" if ret>threshold else "bear" if ret<-threshold else "neutral"
        pred_class=max(("bull","neutral","bear"),key=lambda k:float(row[k]))
        con.execute("UPDATE predictions SET outcome_price=?,outcome_class=?,correct=? WHERE id=?",(outcome,actual,int(pred_class==actual),int(row["id"])))
    con.commit(); con.close()

def history(symbol,horizon,n=12):
    con=db(); rows=con.execute("SELECT * FROM predictions WHERE symbol=? AND horizon=? ORDER BY candle_time DESC LIMIT ?",(symbol,horizon,n)).fetchall(); con.close()
    return [dict(r) for r in rows]

def performance(symbol,horizon):
    con=db(); rows=con.execute("SELECT correct FROM predictions WHERE symbol=? AND horizon=? AND correct IS NOT NULL",(symbol,horizon)).fetchall(); con.close()
    vals=[int(r["correct"]) for r in rows]; return {"evaluated":len(vals),"accuracy":sum(vals)/len(vals) if vals else None}

def warm_all_models():
    # BTC first so the default page becomes useful quickly, then the rest sequentially.
    order=["BTCUSDT","ETHUSDT","SUIUSDT","TAOUSDT","FETUSDT"]
    for symbol in order:
        try:
            df=cached_klines(symbol,30000)
            for horizon in ("1h","4h","15m"):
                try:
                    model=train_model(symbol,horizon,df)
                    print("MODEL_WARMUP",symbol,horizon,{
                        "samples":model["samples"],
                        "balanced_accuracy":round(model["balanced_accuracy"],4)
                    },flush=True)
                except Exception as e:
                    print(f"MODEL_WARMUP_ERROR {symbol} {horizon} {type(e).__name__}: {e}",flush=True)
        except Exception as e:
            print(f"DATA_WARMUP_ERROR {symbol} {type(e).__name__}: {e}",flush=True)

@app.on_event("startup")
def startup_warmup():
    threading.Thread(target=warm_all_models,daemon=True).start()

@app.get("/")
def home(): return FileResponse(ROOT/"index.html")

@app.get("/api/market")
def market(symbol:str="BTCUSDT",horizon:str="1h"):
    symbol=symbol.upper()
    if symbol not in SUPPORTED: raise HTTPException(400,f"Desteklenmeyen sembol: {symbol}")
    if horizon not in HORIZONS: raise HTTPException(400,"horizon: 15m, 1h veya 4h olmali")
    cache_key=(symbol,horizon); now=time.time()
    cached=RESPONSE_CACHE.get(cache_key)
    if cached and now-cached["created_at"]<RESPONSE_TTL:
        out=dict(cached["payload"]); out["cached"]=True; out["server_time"]=int(now); return out

    started=time.time()
    try:
        # Never train on the request path. Recent candles are enough for the chart + inference.
        df=cached_klines(symbol,1000)
        candle_time=int(df["time"].iloc[-1])
        model_ready=model_is_fresh(symbol,horizon)
        if not model_ready:
            start_background_training(symbol,horizon)
            payload={"ok":True,"source":df.attrs.get("source","Market REST"),"symbol":symbol,"horizon":horizon,
              "candles":df.tail(240).to_dict("records"),"prediction":None,"model_status":"warming",
              "history":history(symbol,horizon),"performance":performance(symbol,horizon),
              "server_time":int(time.time()),"latency_ms":int((time.time()-started)*1000),"cached":False}
            RESPONSE_CACHE[cache_key]={"created_at":time.time(),"payload":payload}
            return payload

        pred=infer(symbol,horizon,df)
        save_prediction(symbol,horizon,candle_time,pred); evaluate_due(symbol,horizon,df)
        payload={"ok":True,"source":df.attrs.get("source","Market REST"),"symbol":symbol,"horizon":horizon,
          "candles":df.tail(240).to_dict("records"),"prediction":pred,"model_status":"ready",
          "history":history(symbol,horizon),"performance":performance(symbol,horizon),
          "server_time":int(time.time()),"latency_ms":int((time.time()-started)*1000),"cached":False}
        RESPONSE_CACHE[cache_key]={"created_at":time.time(),"payload":payload}
        return payload
    except Exception as e:
        raise HTTPException(502,f"Piyasa verisi/model hatasi: {type(e).__name__}: {e}")

@app.get("/api/health")
def health(): return {"ok":True,"version":"0.3.1","time":int(time.time())}

if __name__=="__main__":
    import uvicorn
    uvicorn.run("app:app",host="0.0.0.0",port=int(os.getenv("PORT","8080")),reload=False)
