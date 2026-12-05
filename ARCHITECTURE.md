# Production Architecture

Data: Binance OHLCV, then funding/open interest/taker flow.
Model: current multinomial logistic baseline; next LightGBM + calibrated probabilities + temporal ensemble.
Validation: time-ordered and later walk-forward only; never shuffle time-series.
Ledger: every forecast is stored before outcome and settled after its horizon.
Production: move SQLite to persistent Postgres before relying on long-term live-performance history.
Metrics: accuracy, log loss, Brier score, calibration, fee/slippage-aware paper PnL and max drawdown.
