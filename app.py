from __future__ import annotations

import os, sqlite3, time
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parent
DB_PATH=ROOT/"radar.db"
BINANCE_BASE=os.getenv("BINANCE_BASE","https://api.binance.com")
BYBIT_BASE=os.getenv("BYBIT_BASE","https://api.bybit.com")
SUPPORTED={"BTCUSDT","ETHUSDT","SUIUSDT","TAOUSDT","FETUSDT"}
HORIZONS={"15m":1,"1h":4,"4h":16}
MODEL_CACHE:dict[tuple[str,str],dict[str,Any]]={}
MODEL_TTL=6*60*60
app=FastAPI(title="Crypto AI Radar",version="0.2.1")

def db():
    con=sqlite3.connect(DB_PATH); con.row_factory=sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS predictions (
      id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT NOT NULL, horizon TEXT NOT NULL,
      candle_time INTEGER NOT NULL, created_at INTEGER NOT NULL, price REAL NOT NULL,
      bull REAL NOT NULL, neutral REAL NOT NULL, bear REAL NOT NULL, target REAL NOT NULL,
      model_accuracy REAL, outcome_price REAL, outcome_class TEXT, correct INTEGER,
      UNIQUE(symbol,horizon,candle_time))""")
    con.commit(); return con

def fetch_klines(symbol,limit=1000):
    errors=[]
    # Primary provider: Bybit public V5. Railway regions can receive HTTP 451 from Binance.
    for category in ("linear","spot"):
        try:
            r=requests.get(f"{BYBIT_BASE}/v5/market/kline",
                params={"category":category,"symbol":symbol,"interval":"15","limit":min(limit,1000)},timeout=12)
            r.raise_for_status(); payload=r.json()
            if payload.get("retCode")!=0:
                raise RuntimeError(payload.get("retMsg") or "Bybit API error")
            raw=payload.get("result",{}).get("list",[])
            if not raw:
                raise RuntimeError("bos veri")
            raw=list(reversed(raw))
            df=pd.DataFrame([{"time":int(int(x[0])//1000),"open":float(x[1]),"high":float(x[2]),"low":float(x[3]),"close":float(x[4]),"volume":float(x[5])} for x in raw])
            df.attrs["source"]=f"Bybit {category.title()} REST"
            return df
        except Exception as e:
            errors.append(f"Bybit {category}: {type(e).__name__}: {e}")

    # Fallback for environments where Binance is available.
    try:
        r=requests.get(f"{BINANCE_BASE}/api/v3/klines",params={"symbol":symbol,"interval":"15m","limit":min(limit,1000)},timeout=12)
        r.raise_for_status(); raw=r.json()
        if not isinstance(raw,list) or not raw: raise RuntimeError("bos veri")
        df=pd.DataFrame([{"time":int(x[0]//1000),"open":float(x[1]),"high":float(x[2]),"low":float(x[3]),"close":float(x[4]),"volume":float(x[5])} for x in raw])
        df.attrs["source"]="Binance Spot REST"
        return df
    except Exception as e:
        errors.append(f"Binance: {type(e).__name__}: {e}")
    raise RuntimeError(" | ".join(errors))

def rsi(s,n=14):
    d=s.diff(); up=d.clip(lower=0).rolling(n).mean(); down=(-d.clip(upper=0)).rolling(n).mean()
    return (100-(100/(1+up/down.replace(0,np.nan)))).fillna(50)

def feature_frame(df):
    x=pd.DataFrame(index=df.index); c=df["close"]; v=df["volume"]
    x["ret1"]=c.pct_change(1); x["ret4"]=c.pct_change(4); x["ret12"]=c.pct_change(12)
    x["sma10"]=c/c.rolling(10).mean()-1; x["sma20"]=c/c.rolling(20).mean()-1; x["sma50"]=c/c.rolling(50).mean()-1
    x["rsi14"]=(rsi(c)-50)/50; x["vol20"]=c.pct_change().rolling(20).std()
    x["range"]=(df["high"]-df["low"])/c; x["vol_z"]=(v-v.rolling(20).mean())/v.rolling(20).std()
    return x.replace([np.inf,-np.inf],np.nan)

def class_labels(df,steps):
    future=df["close"].shift(-steps)/df["close"]-1; threshold={1:.0015,4:.003,16:.006}[steps]
    y=pd.Series("neutral",index=df.index,dtype="object"); y[future>threshold]="bull"; y[future<-threshold]="bear"
    return y,future

def train_model(symbol,horizon,df):
    steps=HORIZONS[horizon]; X=feature_frame(df); y,future=class_labels(df,steps)
    data=X.copy(); data["y"]=y; data["future_ret"]=future; data=data.dropna()
    if len(data)<250 or data["y"].nunique()<3: raise RuntimeError("Model egitimi icin yeterli veri yok")
    cols=list(X.columns); cut=max(200,int(len(data)*.8)); train=data.iloc[:cut]; test=data.iloc[cut:]
    pipe=Pipeline([("scale",StandardScaler()),("clf",LogisticRegression(max_iter=800,class_weight="balanced",random_state=42))])
    pipe.fit(train[cols],train["y"]); pred=pipe.predict(test[cols]); proba=pipe.predict_proba(test[cols])
    result={"pipe":pipe,"features":cols,"trained_at":time.time(),"accuracy":float(accuracy_score(test["y"],pred)) if len(test) else None,
      "log_loss":float(log_loss(test["y"],proba,labels=pipe.named_steps["clf"].classes_)) if len(test) else None,
      "class_returns":train.groupby("y")["future_ret"].median().to_dict(),"samples":int(len(data))}
    MODEL_CACHE[(symbol,horizon)]=result; return result

def get_model(symbol,horizon,df):
    cached=MODEL_CACHE.get((symbol,horizon))
    return cached if cached and time.time()-cached["trained_at"]<MODEL_TTL else train_model(symbol,horizon,df)

def infer(symbol,horizon,df):
    model=get_model(symbol,horizon,df); X=feature_frame(df); row=X.iloc[[-1]][model["features"]]
    if row.isna().any(axis=None): row=X.dropna().iloc[[-1]][model["features"]]
    probs=model["pipe"].predict_proba(row)[0]; classes=list(model["pipe"].named_steps["clf"].classes_)
    p={k:float(v) for k,v in zip(classes,probs)}
    for k in ("bull","neutral","bear"): p.setdefault(k,0.0)
    price=float(df["close"].iloc[-1]); expected=sum(p[k]*float(model["class_returns"].get(k,0)) for k in p)
    direction=max(("bull","neutral","bear"),key=lambda k:p[k])
    return {"probabilities":p,"direction":direction,"confidence":p[direction],"target":price*(1+expected),"price":price,
      "model":{"type":"multinomial_logistic_regression","accuracy":model["accuracy"],"log_loss":model["log_loss"],"samples":model["samples"],"trained_at":int(model["trained_at"])}}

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

@app.get("/")
def home(): return FileResponse(ROOT/"index.html")

@app.get("/api/market")
def market(symbol:str="BTCUSDT",horizon:str="1h"):
    symbol=symbol.upper()
    if symbol not in SUPPORTED: raise HTTPException(400,f"Desteklenmeyen sembol: {symbol}")
    if horizon not in HORIZONS: raise HTTPException(400,"horizon: 15m, 1h veya 4h olmali")
    try:
        df=fetch_klines(symbol); pred=infer(symbol,horizon,df); candle_time=int(df["time"].iloc[-1])
        save_prediction(symbol,horizon,candle_time,pred); evaluate_due(symbol,horizon,df)
        return {"ok":True,"source":df.attrs.get("source","Market REST"),"symbol":symbol,"horizon":horizon,"candles":df.tail(240).to_dict("records"),
          "prediction":pred,"history":history(symbol,horizon),"performance":performance(symbol,horizon),"server_time":int(time.time())}
    except Exception as e: raise HTTPException(502,f"Piyasa verisi/model hatasi: {type(e).__name__}: {e}")

@app.get("/api/health")
def health(): return {"ok":True,"version":"0.2.1","time":int(time.time())}

if __name__=="__main__":
    import uvicorn
    uvicorn.run("app:app",host="0.0.0.0",port=int(os.getenv("PORT","8080")),reload=False)
