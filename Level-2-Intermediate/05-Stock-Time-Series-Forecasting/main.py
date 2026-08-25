"""
Stock / Time-Series Forecasting — Level 2 (Intermediate)
Topic   : LSTM -> Stock Price Prediction
Dataset : Real AAPL daily prices (data/aapl_stock.csv), ~507 trading days

Pipeline: load close prices -> scale -> build sliding windows -> LSTM
          -> train -> forecast next-day close -> evaluate RMSE/MAE -> plot
Run     : python main.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "aapl_stock.csv")
WINDOW = 15
torch.manual_seed(42)


class LSTMForecaster(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])   # use last timestep's hidden state


def make_windows(series, window):
    X, y = [], []
    for i in range(len(series) - window):
        X.append(series[i:i + window])
        y.append(series[i + window])
    return np.array(X), np.array(y)


def main():
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"]).sort_values("Date")
    close = df["AAPL.Close"].values.reshape(-1, 1)
    print(f"Loaded {len(close)} days of real AAPL closing prices "
          f"({df['Date'].min().date()} to {df['Date'].max().date()})")

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(close).flatten()

    split = int(len(scaled) * 0.85)
    train_series, test_series = scaled[:split], scaled[split - WINDOW:]

    X_train, y_train = make_windows(train_series, WINDOW)
    X_test, y_test = make_windows(test_series, WINDOW)

    X_train_t = torch.tensor(X_train, dtype=torch.float32).unsqueeze(-1)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).unsqueeze(-1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).unsqueeze(-1)

    model = LSTMForecaster()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = nn.MSELoss()

    epochs = 150
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        pred = model(X_train_t)
        loss = criterion(pred, y_train_t)
        loss.backward()
        optimizer.step()
        if epoch % 30 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{epochs}  loss={loss.item():.6f}")

    model.eval()
    with torch.no_grad():
        preds_scaled = model(X_test_t).numpy().flatten()

    preds = scaler.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()
    actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    rmse = np.sqrt(mean_squared_error(actual, preds))
    mae = mean_absolute_error(actual, preds)
    naive_rmse = np.sqrt(mean_squared_error(actual[1:], actual[:-1]))  # "predict = yesterday's price"
    print(f"\nLSTM  RMSE: ${rmse:.2f}   MAE: ${mae:.2f}")
    print(f"Naive baseline (predict = previous day) RMSE: ${naive_rmse:.2f}")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(actual, label="Actual close ($)")
    ax.plot(preds, label="LSTM forecast ($)")
    ax.set_title("AAPL Close Price: Actual vs LSTM Forecast (test set)")
    ax.set_xlabel("Trading day (test period)")
    ax.set_ylabel("Price ($)")
    ax.legend()
    os.makedirs("output", exist_ok=True)
    fig.savefig("output/forecast.png", dpi=120)
    torch.save(model.state_dict(), "output/lstm_forecaster.pt")
    print("Saved -> output/forecast.png, output/lstm_forecaster.pt")


if __name__ == "__main__":
    main()
