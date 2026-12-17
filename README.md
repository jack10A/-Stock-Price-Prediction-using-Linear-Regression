<div align="center">

# Stock Price Prediction

Predicting the next day's close from the previous day's prices, with a naive baseline to show how little the model actually adds.

![Python 3](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white&style=flat-square)
![pandas](https://img.shields.io/badge/pandas-2.0%2B-150458?logo=pandas&logoColor=white&style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white&style=flat-square)
![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-FF4B4B?logo=streamlit&logoColor=white&style=flat-square)

</div>

![The app predicting the next-day close for Apple](screenshot-app.png)

## What this is

A linear regression that predicts tomorrow's closing price from today's open, high, low, close, volume and a few derived features, on 505 US tickers from 2014 to 2017. Every run is scored against a baseline that simply assumes tomorrow's close equals today's.

The baseline is the point. It shows what the model is really worth.

## The correction

The first version of this project, still in `01_linear_regression_stock_prediction.py`, predicted the **same day's** close from that day's open, high, low and volume. The high and the low of a day are the answer written out in two parts, so the model scored:

| Version | MSE | R² |
|---|---|---|
| Original, same-day target | 0.52 | 1.0000 |

The fitted coefficients show why: close ≈ -0.54 × open + 0.79 × high + 0.75 × low. It was reconstructing the close from the day's own range, not forecasting anything. That number was never a result, and the description that called it "near-perfect accuracy" was wrong.

`02_next_day_prediction.py` replaces it: the target is the close of day t+1, and every feature comes from day t or earlier.

## The honest version

504 tickers, 361,952 training rows and 125,415 test rows, split by date at 2017-01-01, so nothing from the test period was seen in training. The file holds 505 tickers; APTV has only 18 rows, which leaves nothing once the 20-day rolling features are built, so it drops out.

| Model | MAE | RMSE | R² (price) | R² (the move) | Direction |
|---|---|---|---|---|---|
| Linear regression | 0.845 | 2.062 | 0.9997 | -0.00003 | 50.8% |
| Naive (tomorrow = today) | 0.845 | 2.063 | 0.9997 | — | — |

Read that table plainly: the model is **not** better than assuming tomorrow's close equals today's. The mean absolute error is the same to three decimals, the R² on the actual move is zero, and it guesses the direction of the move correctly about half the time, which is a coin flip.

The R² of 0.9997 is real but it measures how little a price moves from one day to the next, not how well the model predicts. Any model that copies today's price scores the same.

Across all 125,415 test rows the median absolute error is $0.427 for the model and $0.430 for the baseline. Scored ticker by ticker the medians are $0.61 and $0.60, and the model beats the baseline on 240 of the 504 tickers, which is what a coin toss would look like.

![Predicted and actual next-day close for Apple in 2017](chart_prediction.png)

![Absolute error on the same test split, model against baseline](chart_error_distribution.png)

## The app

A Streamlit app for one ticker at a time: pick a ticker from the bundled data or upload your own CSV with the same columns, choose how many days to display, and read the model against the baseline.

![The app on Amazon](screenshot-app-amzn.png)

```bash
pip install -r requirements.txt
streamlit run app.py     # then open http://localhost:8501
```

For each ticker it fits on the first 80% of the rows and scores the last 20%, then shows the predicted and actual closes, the distribution of absolute errors for both model and baseline, and the four scores.

## Data

`2) Stock Prices Data Set.csv`: 497,472 rows, one per ticker per trading day, 505 tickers, 2014-01-02 to 2017-12-29, columns `symbol, date, open, high, low, close, volume`.

## Files

- `01_linear_regression_stock_prediction.py` the original, kept for reference. Its target leaks, see above.
- `02_next_day_prediction.py` the corrected experiment, writes `results.json` and `per_ticker_results.csv`
- `make_figures.py` builds the two charts above
- `app.py` the Streamlit app
- `requirements.txt` dependencies
