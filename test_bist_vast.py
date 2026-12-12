import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

import bist_app
from bist_vast import PaperRisk, PaperRules, evaluate, metrics, model_panel, portfolio_market_data, simulate, training_rows


def market_data(seed=19, sessions=230):
    generator = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=sessions).strftime("%Y-%m-%d")

    def bars():
        close = 100 * np.exp(np.cumsum(generator.normal(.0005, .02, sessions)))
        open_ = close * np.exp(generator.normal(0, .025, sessions))
        return pd.DataFrame({
            "date": dates, "close": close, "open": open_,
            "high": np.maximum(open_, close) * 1.01, "low": np.minimum(open_, close) * .99,
            "volume": generator.integers(200, 10000, sessions),
        })

    return bars(), {f"S{i:02d}": bars() for i in range(12)}


class WalkForwardTests(unittest.TestCase):
    def test_portfolio_feed_aligns_bars_and_excludes_untradable_sessions(self):
        bench, stocks = market_data(sessions=260)
        stock = stocks["S00"].drop(index=256).copy()
        stock.loc[257, "volume"] = 0
        market = portfolio_market_data({"S00": stock}, bench)
        self.assertEqual(len(market["dates"]), 253)
        self.assertEqual(len(market["regimes"]), 253)
        self.assertEqual(market["prices"]["S00"][-4:-2], [None, None])
        self.assertEqual(market["prices"]["S00"][-1], stock.iloc[-1][["open", "close"]].tolist())
        json.dumps(market, allow_nan=False)

    def test_labels_mature_on_benchmark_calendar(self):
        bench, stocks = market_data()
        stocks["S00"] = stocks["S00"].drop(index=202)
        panel, _ = model_panel(stocks, bench, bist_app.features)
        before_gap = panel[(panel.symbol == "S00") & (panel.session == 201)].iloc[0]
        self.assertTrue(pd.isna(before_gap.execution_return))
        self.assertTrue(pd.isna(before_gap.target_3d))
        self.assertTrue(panel[panel.session == 229].target_1d.isna().all())
        for horizon in (1, 3, 5):
            train = training_rows(panel, f"target_{horizon}d", horizon, 210)
            self.assertEqual(train.session.max(), 210 - horizon)

    def test_costs_position_limit_and_no_replacement(self):
        prices = pd.DataFrame({"date": ["a", "b", "c"], "open": [100, 100, 100], "close": [100, 101, 102]})
        ranked = pd.DataFrame({"session": [0, 0, 1, 1], "execution_return": [np.nan, .05, .02, .99]})
        rules = PaperRules()
        missed, filled = simulate(ranked, prices, 0, rules)
        self.assertEqual(missed["missing"]["TOP1"], 1)
        self.assertEqual(missed["returns"]["TOP1"], 0)
        self.assertAlmostEqual(filled["exposure"]["TOP1"], rules.max_position)
        expected = rules.max_position * (1.02 * (.999 / 1.001) ** 2 - 1)
        self.assertAlmostEqual(filled["returns"]["TOP1"], expected)
        self.assertAlmostEqual(filled["returns"]["BIST100"], .02)

    def test_risk_pause_and_drawdown_from_initial_equity(self):
        rules = PaperRules(pause_sessions=2)
        risk = PaperRisk()
        self.assertTrue(risk.settle(-.05, rules))
        self.assertEqual([risk.exposure("BULLISH", rules) for _ in range(3)], [0, 0, 1])
        self.assertEqual(risk.exposure("BEARISH", rules), .5)
        self.assertFalse(risk.settle(-.035, rules))
        self.assertFalse(risk.settle(-.035, rules))
        self.assertTrue(risk.settle(-.035, rules))
        summary = metrics([-.10, .05])
        self.assertAlmostEqual(summary["max_drawdown"], .10)
        self.assertAlmostEqual(summary["profit_factor"], .50)
        self.assertIsNone(metrics([.01, .02])["sortino"])

    def test_full_walk_forward_and_snapshot(self):
        bench, stocks = market_data(sessions=238)
        panel, cols = model_panel(stocks, bench, bist_app.features)
        report = evaluate(panel, cols, bench)
        self.assertEqual(len(report["folds"]), 2)
        self.assertEqual(len(report["curve"]), report["sessions"] + 1)
        self.assertEqual(report["end"], bench.date.iloc[-1])
        self.assertEqual(set(report["strategies"]), {"TOP1", "TOP3", "TOP5", "TOP12", "BIST100"})
        for name, summary in report["strategies"].items():
            self.assertAlmostEqual(report["curve"][-1][name] - 1, summary["return"])
            self.assertEqual(sum(v["sessions"] for v in summary["regimes"].values()), report["sessions"])
        self.assertGreater(report["model_health"]["out_of_sample"]["VaST"]["samples"], 0)
        json.dumps(report, allow_nan=False)

        with TemporaryDirectory() as directory, patch.object(bist_app, "DB_PATH", Path(directory) / "test.db"):
            self.assertEqual(bist_app.backtest()["status"], "warming")
            con = bist_app.db()
            latest = bench.date.iloc[-1]
            con.execute("INSERT INTO scans(scan_date) VALUES(?)", (latest,))
            con.commit()
            con.close()
            with patch.object(bist_app, "evaluate", return_value=report):
                bist_app.update_backtest(latest, (panel, cols, bench, {1: (None, .25)}), False)
            payload = bist_app.backtest()
            self.assertEqual(payload["status"], "ready")
            self.assertEqual(payload["report"]["model_health"]["active_baseline_weights"], {"1": .25})
            self.assertEqual(bist_app.dashboard()["scan"]["model_auc"], report["model_health"]["out_of_sample"]["VaST"]["auc"])


if __name__ == "__main__":
    unittest.main()
