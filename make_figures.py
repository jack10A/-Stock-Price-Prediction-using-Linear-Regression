"""Figures for the README: predicted vs actual, and model against naive error."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

DATA = "2) Stock Prices Data Set.csv"
FEATURES = [
    "open", "high", "low", "close", "volume",
    "ret_1", "range_pct", "close_open_pct",
    "close_to_ma5", "ma5_to_ma10", "vol5", "volume_ratio",
]
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def prep(df):
    df = df.sort_values("date").copy()
    df["ret_1"] = df["close"].pct_change()
    df["range_pct"] = (df["high"] - df["low"]) / df["close"]
    df["close_open_pct"] = (df["close"] - df["open"]) / df["open"]
    df["ma5"] = df["close"].rolling(5).mean()
    df["ma10"] = df["close"].rolling(10).mean()
    df["vol5"] = df["ret_1"].rolling(5).std()
    df["vol_ma20"] = df["volume"].rolling(20).mean()
    df["close_to_ma5"] = df["close"] / df["ma5"] - 1
    df["ma5_to_ma10"] = df["ma5"] / df["ma10"] - 1
    df["volume_ratio"] = df["volume"] / df["vol_ma20"]
    df["next_close"] = df["close"].shift(-1)
    return df.dropna(subset=FEATURES + ["next_close"])


raw = pd.read_csv(DATA, parse_dates=["date"])

# figure 1: one ticker, test period
ticker = "AAPL"
d = prep(raw[raw["symbol"] == ticker])
cut = int(len(d) * 0.8)
train, test = d.iloc[:cut], d.iloc[cut:]
m = LinearRegression().fit(train[FEATURES], train["next_close"])
test = test.assign(pred=m.predict(test[FEATURES]))

fig, ax = plt.subplots(figsize=(10, 3.8))
ax.plot(test["date"], test["next_close"], label="Actual next-day close", color="#1f4e79", lw=1.5)
ax.plot(test["date"], test["pred"], label="Predicted", color="#d1495b", lw=1.3)
ax.plot(test["date"], test["close"], label="Naive (today's close)", color="#8a8f98", lw=1, ls="--")
ax.set_title(f"{ticker}, 2017 test period: model and baseline against the real close")
ax.set_ylabel("Price ($)")
ax.legend(frameon=False, loc="upper left")
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("chart_prediction.png")
print("chart_prediction.png", f"model MAE {mean_absolute_error(test['next_close'], test['pred']):.3f}")

# figure 2: absolute error, model vs naive, on the same pooled 2017 date split as results.json
df = raw.sort_values(["symbol", "date"]).copy()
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
df["next_close"] = g["close"].shift(-1)
df = df.dropna(subset=FEATURES + ["next_close"])

train = df[df["date"] < "2017-01-01"]
test = df[df["date"] >= "2017-01-01"]
pooled = LinearRegression().fit(train[FEATURES], train["next_close"])
pred = pooled.predict(test[FEATURES])

em = np.abs(test["next_close"].to_numpy() - pred)
en = np.abs(test["next_close"].to_numpy() - test["close"].to_numpy())

fig, ax = plt.subplots(figsize=(6.4, 3.6))
bins = np.linspace(0, 6, 60)
ax.hist(em, bins=bins, alpha=0.6, label=f"Model (median {np.median(em):.2f})", color="#d1495b")
ax.hist(en, bins=bins, alpha=0.5, label=f"Naive (median {np.median(en):.2f})", color="#8a8f98")
ax.set_xlabel("Absolute error on next-day close ($)")
ax.set_ylabel("Rows")
ax.legend(frameon=False)
ax.set_title("Model and baseline make the same size of error")
fig.tight_layout()
fig.savefig("chart_error_distribution.png")
print("chart_error_distribution.png", f"median model {np.median(em):.3f} vs naive {np.median(en):.3f}", "rows", len(em))
