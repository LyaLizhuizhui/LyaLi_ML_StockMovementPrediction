# A-Share Stock Prediction Competition

This machine learning project predicts daily price direction for a fixed set of 500 Chinese A-share stocks. A prediction of `1` means the stock's unadjusted closing price rose from the previous exchange trading day. A prediction of `0` means it fell or stayed the same.

## Notebook workflow

Run the notebooks in order with the Jupyter kernel working directory set to `notebooks/`. The notebooks use pandas, NumPy, and scikit-learn. Refreshing prices also requires internet access, yfinance, and Matplotlib.

1. [Data Collection](notebooks/01_data_collection.ipynb) refreshes `data/historical_prices.csv` from Yahoo Finance.
2. [Feature engineering](notebooks/02_feature_engineering.ipynb) builds per-stock price and volume features and writes `data/features.csv`.
3. [Model training](notebooks/03_model_training.ipynb) compares baseline classifiers on a chronological split using macro F1 and accuracy.

If `data/historical_prices.csv` is already available, start with feature engineering.

## Competition rules


| Split      | Prediction dates      | Information cutoff for both dates             |
| ---------- | --------------------- | --------------------------------------------- |
| Validation | November 12–13, 2026 | November 11, 2026                             |
| Test       | December 10–11, 2026 | December 9, 2026 at 15:00 China Standard Time |

`submission.csv` combines both splits and contains 2,000 data rows with exactly `id,prediction`. Macro F1 determines ranking, accuracy breaks ties, and the course grade has a separate accuracy gate above 50%.

The course ZIP includes the same CSV, `predict.py`, fitted `artifacts/` (up to 20 MiB), frozen `data/` (up to 10 MiB), and an English `report.pdf` (up to three pages). The script must reproduce every submitted label offline on a CPU without refitting.
