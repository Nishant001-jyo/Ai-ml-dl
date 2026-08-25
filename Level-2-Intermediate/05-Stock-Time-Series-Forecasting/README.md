# 📈 Stock / Time-Series Forecasting

**Level:** 🟡 Intermediate | **Topic:** LSTM | **Roadmap section:** 7. RNN / Sequence Models → LSTM

## What it does
Forecasts next-day AAPL closing price from a 15-day sliding window using an
LSTM, on real historical AAPL prices (506 trading days, Feb 2015–Feb 2017).

## Concepts practiced
- Sliding-window sequence construction for time series
- `MinMaxScaler` (fit on train only, applied to test — avoids leakage)
- `nn.LSTM` in PyTorch, using the last hidden state to predict the next value
- **Comparing against a naive baseline** ("tomorrow = today") — a crucial
  sanity check for time series that beginners often skip

## How to run
```bash
pip install -r requirements.txt
python main.py
```
Outputs `output/forecast.png` (actual vs predicted) and the trained model.

## Sample output & an important lesson
```
LSTM  RMSE: $1.90   MAE: $1.46
Naive baseline (predict = previous day) RMSE: $1.32
```
The naive baseline is *competitive with or better than* the LSTM here —
that's expected and realistic: daily stock prices are close to a random
walk, so short-horizon price forecasting is genuinely hard. This is a good
talking point in interviews: a forecasting model is only useful if it beats
this baseline by a meaningful margin.

## Next steps to extend it
- Forecast *returns* (% change) instead of raw price — usually more stationary
- Add technical indicators as extra input features (MA, RSI, volume)
- Try a Transformer-based forecaster and compare
