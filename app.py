"""Streamlit app: next-day close prediction for one ticker, with a naive baseline."""
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BUNDLED = "2) Stock Prices Data Set.csv"
FEATURES = [
    "open", "high", "low", "close", "volume",
    "ret_1", "range_pct", "close_open_pct",
    "close_to_ma5", "ma5_to_ma10", "vol5", "volume_ratio",
]
TEST_FRACTION = 0.2

st.set_page_config(page_title="Next-day close prediction", page_icon="📈", layout="wide")


@st.cache_data(show_spinner=False)
def load_bundled():
    df = pd.read_csv(BUNDLED, parse_dates=["date"])
    return df


def features_for(df: pd.DataFrame) -> pd.DataFrame:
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


def run(df: pd.DataFrame):
    cut = int(len(df) * (1 - TEST_FRACTION))
    train, test = df.iloc[:cut], df.iloc[cut:]
    model = LinearRegression().fit(train[FEATURES], train["next_close"])
    test = test.assign(pred=model.predict(test[FEATURES]))
    return test


st.title("Next-day close prediction")
st.caption("Every feature comes from the day before the one being predicted. A naive baseline is shown next to the model.")

with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("Use your own CSV (symbol, date, open, high, low, close, volume)", type="csv")
    if uploaded is not None:
        source = pd.read_csv(uploaded, parse_dates=["date"])
        st.caption(f"Using {uploaded.name}")
    else:
        source = load_bundled()
        st.caption(f"Bundled dataset: {source['symbol'].nunique()} tickers, {source['date'].min():%Y-%m-%d} to {source['date'].max():%Y-%m-%d}")

    tickers = sorted(source["symbol"].unique())
    default = tickers.index("AAPL") if "AAPL" in tickers else 0
    ticker = st.selectbox("Ticker", tickers, index=default)
    window = st.slider("Days shown in the chart", min_value=20, max_value=250, value=120, step=10)
    st.caption("The model is fitted on the first 80% of that ticker's rows and scored on the last 20%.")

rows = features_for(source[source["symbol"] == ticker])
if len(rows) < 60:
    st.error("Not enough rows for this ticker.")
    st.stop()

test = run(rows)
today = test["close"].to_numpy()
actual = test["next_close"].to_numpy()
pred = test["pred"].to_numpy()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Model MAE", f"{mean_absolute_error(actual, pred):.3f}", help="Mean absolute error on next-day close, test period")
c2.metric("Naive MAE", f"{mean_absolute_error(actual, today):.3f}", help="Error if tomorrow's close is taken to be today's close")
c3.metric("Model R2 on price", f"{r2_score(actual, pred):.4f}")
c4.metric("Model R2 on the move", f"{r2_score(actual - today, pred - today):.4f}", help="R2 on the change itself. Near zero means the model does not predict the direction or size of the move.")

view = test.tail(window)
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.plot(view["date"], view["next_close"], label="Actual close", color="#1f4e79", linewidth=1.6)
ax.plot(view["date"], view["pred"], label="Predicted close", color="#d1495b", linewidth=1.4)
ax.plot(view["date"], view["close"], label="Today's close (naive)", color="#8a8f98", linewidth=1, linestyle="--")
ax.set_ylabel("Price")
ax.legend(loc="upper left", frameon=False)
ax.grid(alpha=0.25)
st.pyplot(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("Errors")
    fig2, ax2 = plt.subplots(figsize=(5.5, 3.6))
    ax2.hist(np.abs(actual - pred), bins=40, alpha=0.65, label="Model", color="#d1495b")
    ax2.hist(np.abs(actual - today), bins=40, alpha=0.5, label="Naive", color="#8a8f98")
    ax2.set_xlabel("Absolute error on next-day close")
    ax2.set_ylabel("Days")
    ax2.legend(frameon=False)
    st.pyplot(fig2, use_container_width=True)
with right:
    st.subheader("Scores")
    table = pd.DataFrame([
        {"model": "Linear regression",
         "MAE": mean_absolute_error(actual, pred),
         "RMSE": float(np.sqrt(mean_squared_error(actual, pred))),
         "R2 (price)": r2_score(actual, pred),
         "R2 (move)": r2_score(actual - today, pred - today)},
        {"model": "Naive (tomorrow = today)",
         "MAE": mean_absolute_error(actual, today),
         "RMSE": float(np.sqrt(mean_squared_error(actual, today))),
         "R2 (price)": r2_score(actual, today),
         "R2 (move)": np.nan},
    ]).set_index("model")
    st.dataframe(table.style.format("{:.4f}"), use_container_width=True)

st.caption(f"{ticker}: {len(rows)} rows with a full feature set, {len(test)} in the test period. Data: {rows['date'].min():%Y-%m-%d} to {rows['date'].max():%Y-%m-%d}.")
