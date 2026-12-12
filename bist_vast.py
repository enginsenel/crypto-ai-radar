"""Date-aligned model training and paper-only VaST walk-forward evaluation."""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


HORIZONS = (1, 3, 5)
TOP_COUNTS = (1, 3, 5, 12)
REGIMES = ("BULLISH", "NEUTRAL", "BEARISH")
MIN_TRAIN_SESSIONS = 150
LOOKBACK = 252
REFIT_SESSIONS = 21
VALIDATION_SESSIONS = 42


@dataclass(frozen=True)
class PaperRules:
    commission_bps: float = 10
    slippage_bps: float = 10
    max_position: float = .40
    drawdown_limit: float = .10
    daily_loss_limit: float = .04
    pause_sessions: int = 10
    neutral_exposure: float = .75
    bearish_exposure: float = .50


def regime(momentum):
    if momentum > .03:
        return "BULLISH"
    if momentum < -.03:
        return "BEARISH"
    return "NEUTRAL"


def portfolio_market_data(stocks, bench, rules=PaperRules()):
    # Publish market bars only. Portfolio weights and simulations stay in the browser.
    benchmark = bench.tail(253)
    dates = benchmark.date.tolist()
    series = {}
    for symbol, stock in sorted(stocks.items()):
        bars = stock.set_index("date").reindex(dates)[["open", "close", "volume"]]
        series[symbol] = [
            [float(open_), float(close)] if volume > 0 and 0 < open_ < np.inf and 0 < close < np.inf else None
            for open_, close, volume in bars.itertuples(index=False, name=None)
        ]
    return {
        "dates": dates,
        "regimes": [regime(value) if pd.notna(value) else None for value in bench.close.pct_change(20).tail(len(dates))],
        "prices": series,
        "rules": asdict(rules),
    }


def model_panel(data, bench, features):
    calendar = pd.Index(bench.date)
    frames = []
    for symbol, bars in sorted(data.items()):
        bars = bars.set_index("date").reindex(calendar).reset_index()
        fields = features(bars, bench)
        feature_columns = list(fields.columns)
        fields["session"] = np.arange(len(calendar))
        fields["date"] = calendar
        fields["symbol"] = symbol
        fields["close"] = bars.close
        fields["day_return"] = bars.close.pct_change()
        fields["rsi_raw"] = fields.rsi14 * 50 + 50
        for horizon in HORIZONS:
            tradable = (bars.volume.shift(-1) > 0) & (bars.volume.shift(-horizon) > 0)
            returns = (bars.close.shift(-horizon) / bars.open.shift(-1) - 1).where(tradable)
            fields[f"target_{horizon}d"] = (returns > 0).where(returns.notna())
            if horizon == 1:
                fields["execution_return"] = returns
        frames.append(fields[bars.close.notna() & (bars.volume > 0)].dropna(subset=feature_columns))
    return pd.concat(frames, ignore_index=True).sort_values(["session", "symbol"]), feature_columns


def training_rows(panel, target, horizon, as_of):
    return panel.loc[
        (panel.session >= as_of - LOOKBACK)
        & (panel.session + horizon <= as_of)
    ].dropna(subset=[target])


def fit_models(rows, columns, target):
    labels = rows[target].astype(int)
    tree = LGBMClassifier(
        n_estimators=120, learning_rate=.05, num_leaves=23, min_child_samples=55,
        subsample=.85, subsample_freq=1, colsample_bytree=.82, reg_lambda=.5,
        random_state=42, n_jobs=2, verbosity=-1,
    )
    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300))
    features = rows[columns]
    tree.fit(features, labels)
    with threadpool_limits(limits=2, user_api="blas"):
        baseline.fit(features, labels)
    return tree, baseline


def probabilities(models, x, baseline_weight):
    tree_model, baseline_model = models
    tree = tree_model.predict_proba(x)[:, 1]
    with threadpool_limits(limits=2, user_api="blas"):
        baseline = baseline_model.predict_proba(x)[:, 1]
    return tree * (1 - baseline_weight) + baseline * baseline_weight, tree, baseline


def fit_rankers(panel, columns, as_of):
    rankers = {}
    validation_start = as_of - VALIDATION_SESSIONS + 1
    for horizon in HORIZONS:
        target = f"target_{horizon}d"
        rows = training_rows(panel, target, horizon, as_of)
        if rows[target].nunique() < 2:
            raise ValueError("Model eğitimi için iki sonuç sınıfı gerekiyor")
        # End every inner training label before the first validation signal.
        inner = rows[rows.session + horizon < validation_start]
        validation = rows[rows.session >= validation_start]
        weight = 0.0
        if inner[target].nunique() == 2 and validation[target].nunique() == 2:
            candidates = fit_models(inner, columns, target)
            blend, tree, _ = probabilities(candidates, validation[columns], .25)
            labels = validation[target].astype(int)
            if brier_score_loss(labels, blend) < brier_score_loss(labels, tree):
                weight = .25
        rankers[horizon] = (fit_models(rows, columns, target), weight)
    return rankers


def rank(rows, columns, rankers):
    scored = rows.copy()
    for horizon, (models, weight) in rankers.items():
        blend, tree, baseline = probabilities(models, scored[columns], weight)
        scored[f"probability_{horizon}d"] = blend
        if horizon == 1:
            scored["tree_probability"] = tree
            scored["baseline_probability"] = baseline
    blend = sum(w * scored[f"probability_{h}d"] for w, h in zip((.50, .30, .20), HORIZONS))
    relative = (scored.rel20.clip(-.25, .25) + .25) / .5
    volume = (scored.volume_z.clip(-3, 3) + 3) / 6
    trend = (scored.ema20.clip(-.20, .20) + .20) / .4
    stability = 1 - scored.vol20.clip(0, .12) / .12
    scored["probability"] = scored.probability_1d
    scored["score"] = 100 * (.68 * blend + .12 * relative + .08 * volume + .08 * trend + .04 * stability)
    return scored.sort_values(["score", "symbol"], ascending=[False, True])


def walk_forward(panel, columns, session_count):
    predictions = []
    folds = []
    sessions = sorted(panel.session.unique())
    if len(sessions) <= MIN_TRAIN_SESSIONS:
        raise ValueError("Walk-forward için yeterli eğitim ve test seansı yok")
    start = int(sessions[MIN_TRAIN_SESSIONS])
    for first in range(start, session_count - 1, REFIT_SESSIONS):
        last = min(first + REFIT_SESSIONS, session_count - 1)
        block = panel[(panel.session >= first) & (panel.session < last)]
        if block.empty:
            continue
        # Each block uses a model fixed before its first signal date.
        rankers = fit_rankers(panel, columns, first - 1)
        predictions.append(rank(block, columns, rankers))
        folds.append({"first_signal": str(block.date.min()), "last_signal": str(block.date.max())})
    if not predictions:
        raise ValueError("Walk-forward için gerçekleşmiş test seansı yok")
    return pd.concat(predictions), folds, start


def metrics(returns):
    values = np.asarray(returns, dtype=float)
    if not len(values):
        return dict.fromkeys(("return", "max_drawdown", "sharpe", "sortino", "profit_factor"))
    equity = np.r_[1.0, np.cumprod(1 + values)]
    drawdown = equity / np.maximum.accumulate(equity) - 1
    volatility = values.std(ddof=1) if len(values) > 1 else 0
    downside = np.sqrt(np.mean(np.minimum(values, 0) ** 2))
    losses = -values[values < 0].sum()
    return {
        "return": float(equity[-1] - 1), "max_drawdown": float(-drawdown.min()),
        "sharpe": float(values.mean() / volatility * np.sqrt(252)) if volatility > 0 else None,
        "sortino": float(values.mean() / downside * np.sqrt(252)) if len(values) > 1 and downside > 0 else None,
        "profit_factor": float(values[values > 0].sum() / losses) if losses > 0 else None,
    }


@dataclass
class PaperRisk:
    equity: float = 1.0
    peak: float = 1.0
    paused: int = 0

    def exposure(self, market, rules):
        if self.paused:
            self.paused -= 1
            return 0.0
        return {"BULLISH": 1.0, "NEUTRAL": rules.neutral_exposure, "BEARISH": rules.bearish_exposure}[market]

    def settle(self, daily_return, rules):
        self.equity *= 1 + daily_return
        self.peak = max(self.peak, self.equity)
        if daily_return <= -rules.daily_loss_limit or self.equity <= self.peak * (1 - rules.drawdown_limit):
            self.paused = rules.pause_sessions
            self.peak = self.equity
            return True
        return False


def simulate(predictions, bench, start, rules):
    ranking = {int(session): group for session, group in predictions.groupby("session", sort=False)}
    states = {count: PaperRisk() for count in TOP_COUNTS}
    momentum = bench.close.pct_change(20)
    commission, slippage = rules.commission_bps / 10000, rules.slippage_bps / 10000
    cost_multiplier = (1 - commission) * (1 - slippage) / ((1 + commission) * (1 + slippage))
    days = []
    for signal in range(start, len(bench) - 1):
        execution = bench.iloc[signal + 1]
        market = regime(momentum.iloc[signal])
        order = ranking.get(signal)
        day = {
            "date": str(execution.date), "regime": market, "returns": {"BIST100": float(execution.close / execution.open - 1)},
            "missing": {}, "filled": {}, "paused": {}, "triggered": {}, "exposure": {}, "cost": {},
        }
        for count, state in states.items():
            name = f"TOP{count}"
            day["paused"][name] = bool(state.paused)
            weight = min(state.exposure(market, rules) / count, rules.max_position)
            selected = order.execution_return.head(count) if order is not None else pd.Series(dtype=float)
            trades = selected.dropna() if weight else selected.iloc[:0]
            # A missing next-session bar is an unfilled simulated order, with no replacement.
            day["missing"][name] = int(count - len(trades)) if weight else 0
            day["filled"][name] = len(trades)
            day["exposure"][name] = weight * len(trades)
            gross = weight * float(trades.sum())
            net = weight * float(((1 + trades) * cost_multiplier - 1).sum())
            day["cost"][name] = gross - net
            day["returns"][name] = net
            day["triggered"][name] = state.settle(net, rules)
        days.append(day)
    return days


def prediction_metrics(rows, probability):
    valid = rows.dropna(subset=["target_1d"])
    y = valid.target_1d.astype(int)
    p = valid[probability]
    return {
        "samples": len(valid),
        "auc": float(roc_auc_score(y, p)) if y.nunique() == 2 else None,
        "balanced_accuracy": float(balanced_accuracy_score(y, p >= .5)) if y.nunique() == 2 else None,
        "brier": float(brier_score_loss(y, p)) if len(y) else None,
    }


def evaluate(panel, columns, bench, rules=PaperRules()):
    predictions, folds, start = walk_forward(panel, columns, len(bench))
    days = simulate(predictions, bench, start, rules)
    names = days[0]["returns"]
    summary = {}
    equity = {name: 1.0 for name in names}
    benchmark_return = metrics([day["returns"]["BIST100"] for day in days])["return"]
    curve = [{"date": str(bench.date.iloc[start]), **equity}]
    for day in days:
        for name in names:
            equity[name] *= 1 + day["returns"][name]
        curve.append({"date": day["date"], **equity})
    for name in names:
        entry = metrics([day["returns"][name] for day in days])
        entry["excess_return"] = entry["return"] - benchmark_return
        entry["regimes"] = {}
        for market in REGIMES:
            returns = [day["returns"][name] for day in days if day["regime"] == market]
            entry["regimes"][market] = {"sessions": len(returns), **metrics(returns)}
        if name != "BIST100":
            entry["risk"] = {
                "paused_sessions": sum(day["paused"][name] for day in days),
                "stop_triggers": sum(day["triggered"][name] for day in days),
                "missing_slots": sum(day["missing"][name] for day in days),
                "filled_slots": sum(day["filled"][name] for day in days),
                "average_exposure": float(np.mean([day["exposure"][name] for day in days])),
                "average_daily_cost": float(np.mean([day["cost"][name] for day in days])),
            }
        summary[name] = entry
    all_health = {name: prediction_metrics(predictions, col) for name, col in (
        ("VaST", "probability_1d"), ("LightGBM", "tree_probability"), ("Lojistik regresyon", "baseline_probability"),
    )}
    recent_start = max(start, len(bench) - 1 - REFIT_SESSIONS)
    return {
        "start": days[0]["date"], "end": days[-1]["date"], "sessions": len(days),
        "folds": folds, "refit_sessions": REFIT_SESSIONS, "training_lookback": LOOKBACK,
        "rules": asdict(rules), "strategies": summary, "curve": curve,
        "model_health": {
            "out_of_sample": all_health,
            "recent": prediction_metrics(predictions[predictions.session >= recent_start], "probability_1d"),
        },
    }
