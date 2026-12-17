"""Next-day close prediction without target leakage.

Every feature comes from day t or earlier. The target is the close of day t+1.
The original script predicted the same day's close from that day's own high and
low, which is why it scored an R2 near 1.0. This script keeps the honest version
and reports a naive baseline (tomorrow's close equals today's close) next to it.
"""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA = "2) Stock Prices Data Set.csv"
SPLIT_DATE = "2017-01-01"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["symbol", "date"]).copy()
    g = df.groupby("symbol", group_keys=False)

    df["ret_1"] = g["close"].pct_change()
    df["range_pct"] = (df["high"] - df["low"]) / df["close"]
    df["close_open_pct"] = (df["close"] - df["open"]) / df["open"]
    df["ma5"] = g["close"].transform(lambda s: s.rolling(5).mean())
    df["ma10"] = g["close"].transform(lambda s: s.rolling(10).mean())
    df["vol5"] = g["ret_1"].transform(lambda s: s.rolling(5).std())
    df["vol_ma20"] = g["volume"].transform(lambda s: s.rolling(20).mean())

    df["close_to_ma5"] = df["close"] / df["ma5"] - 1
    df["ma5_to_ma10"] = df["ma5"] / df["ma10"] - 1
    df["volume_ratio"] = df["volume"] / df["vol_ma20"]

    # target: the next day's close for the same symbol
    df["next_close"] = g["close"].shift(-1)
    return df


def main() -> None:
    raw = pd.read_csv(DATA, parse_dates=["date"])
    df = build_features(raw)

    features = [
        "open", "high", "low", "close", "volume",
        "ret_1", "range_pct", "close_open_pct",
        "close_to_ma5", "ma5_to_ma10", "vol5", "volume_ratio",
    ]

    model_df = df.dropna(subset=features + ["next_close"]).copy()
    train = model_df[model_df["date"] < SPLIT_DATE]
    test = model_df[model_df["date"] >= SPLIT_DATE]

    X_train, y_train = train[features], train["next_close"]
    X_test, y_test = test[features], test["next_close"]

    model = LinearRegression()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    naive = test["close"].to_numpy()

    def metrics(y_true, y_pred, label, today):
        change_true = y_true - today
        change_pred = y_pred - today
        return {
            "model": label,
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2_level": float(r2_score(y_true, y_pred)),
            "mae_of_change": float(mean_absolute_error(change_true, change_pred)),
            "r2_of_change": float(r2_score(change_true, change_pred)) if np.std(change_pred) > 0 else None,
        }

    today = test["close"].to_numpy()
    rows = [metrics(y_test, pred, "Linear regression", today),
            metrics(y_test, naive, "Naive (tomorrow = today)", today)]

    direction_model = float(np.mean(np.sign(pred - today) == np.sign(y_test - today)))
    rows[0]["direction_accuracy"] = direction_model
    rows[1]["direction_accuracy"] = None  # the baseline makes no directional call

    # per-ticker error for the app's table
    per_ticker = (
        test.assign(pred=pred)
        .groupby("symbol")
        .apply(lambda d: pd.Series({
            "rows": len(d),
            "mae_model": mean_absolute_error(d["next_close"], d["pred"]),
            "mae_naive": mean_absolute_error(d["next_close"], d["close"]),
            "r2_model": r2_score(d["next_close"], d["pred"]) if len(d) > 2 else np.nan,
        }))
        .reset_index()
        .sort_values("rows", ascending=False)
    )

    out = {
        "rows_train": int(len(train)),
        "rows_test": int(len(test)),
        "symbols": int(model_df["symbol"].nunique()),
        "date_min": str(model_df["date"].min().date()),
        "date_max": str(model_df["date"].max().date()),
        "split_date": SPLIT_DATE,
        "metrics": rows,
    }
    with open("results.json", "w") as fh:
        json.dump(out, fh, indent=2)
    per_ticker.to_csv("per_ticker_results.csv", index=False)

    print(json.dumps(out, indent=2))
    print("\nBest 5 tickers by model MAE:")
    print(per_ticker.sort_values("mae_model").head(5).to_string(index=False))
    print("\nWorst 5 tickers by model MAE:")
    print(per_ticker.sort_values("mae_model", ascending=False).head(5).to_string(index=False))


if __name__ == "__main__":
    main()
