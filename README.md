# A-Share Stock Prediction Competition

This machine learning project predicts daily price direction for a fixed set of 500 Chinese A-share stocks. A prediction of `1` means the stock's unadjusted closing price rose from the previous exchange trading day. A prediction of `0` means it fell or stayed the same.

## Notebook workflow

Run the notebooks in order with the Jupyter kernel working directory set to `notebooks/`. The notebooks use pandas, NumPy, and scikit-learn. Refreshing prices also requires internet access, yfinance, and Matplotlib.

1. [Data Collection](notebooks/01_data_collection.ipynb) refreshes `data/historical_prices.csv` from Yahoo Finance.
2. [Feature engineering](notebooks/02_feature_engineering.ipynb) builds per-stock price and volume features and writes `data/features.csv`.
3. [Model training](notebooks/03_model_training.ipynb) compares baseline classifiers on a chronological split using macro F1 and accuracy.

If `data/historical_prices.csv` is already available, start with feature engineering.

## Offline submission workflow

Use the **Offline submission bundle** cell in notebook 03 with `bundle_mode = "november"` for a rehearsal. Select a Python kernel with the course versions of NumPy, pandas, SciPy, scikit-learn, joblib, and threadpoolctl. Run through the baseline model comparison, then run the bundle cell. The intervening diagnostics are for model evaluation. Each build checks the package versions and creates a separate directory under `submission_bundle/`.

After the December 9 close, run `python refresh_prices.py` from the project root when Yahoo Finance has published that session's bars. The script appends later stock-date records and preserves existing observations, including the November 11 snapshot. Review the printed coverage and retrieval time, rerun notebook 02, then use `bundle_mode = "final"` in notebook 03.

From the final bundle directory, run the command below after placing the supplied December `test.csv` beside `predict.py`. The bundle contains the November IDs in `data/valid.csv`, so the script emits both splits. For the November rehearsal, point `--test-file` at `../../data/valid.csv` to reproduce the 1,000 November rows.

```text
python predict.py --data-dir data --model-dir artifacts --test-file test.csv --output submission_reproduced.csv
```

Compare the reproduced labels by `id` with the submission file from the same bundle. Put `submission.csv`, `predict.py`, `feature_construction.py`, `artifacts/`, `data/`, and the course report at the root of the final ZIP. The construction module documents how the frozen inputs were derived. Use the same CSV for Kaggle and the ZIP.

The current fallback fits class-weighted logistic regression for each horizon using the 15 ranked inputs, `C=1`, and a threshold of `0.50`. Notebook 03 records the chronological diagnostics and challenger results. A dry run using two historical forecast pairs reproduced all 2,000 labels after extracting the bundle and running the inference command offline.

## Competition rules


| Split      | Prediction dates      | Information cutoff for both dates             |
| ---------- | --------------------- | --------------------------------------------- |
| Validation | November 12–13, 2026 | November 11, 2026                             |
| Test       | December 10–11, 2026 | December 9, 2026 at 15:00 China Standard Time |

`submission.csv` combines both splits and contains 2,000 data rows with exactly `id,prediction`. Macro F1 determines ranking, accuracy breaks ties, and the course grade has a separate accuracy gate above 50%.

The course ZIP includes the same CSV, `predict.py`, fitted `artifacts/` (up to 20 MiB), frozen `data/` (up to 10 MiB), and an English `report.pdf` (up to three pages). The script must reproduce every submitted label offline on a CPU without refitting.
