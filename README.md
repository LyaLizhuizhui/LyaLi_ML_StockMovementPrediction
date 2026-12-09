# A-Share Stock Prediction Competition

This machine learning project predicts daily price direction for a fixed set of 500 Chinese A-share stocks. A prediction of `1` means the stock's unadjusted closing price rose from the previous exchange trading day. A prediction of `0` means it fell or stayed the same.

## Notebooks

Use `notebooks/` as the Jupyter kernel's working directory. The notebooks use pandas, NumPy, and scikit-learn. The data-collection notebook also uses yfinance and Matplotlib.

1. [Data collection](notebooks/01_data_collection.ipynb) refreshes `data/historical_prices.csv` from Yahoo Finance. Skip it when the required price snapshots are available.
2. [Feature engineering](notebooks/02_feature_engineering.ipynb) builds `data/features.csv` from the price history. Run it after a price refresh.
3. [Baseline training](notebooks/03_model_training.ipynb) compares models on a chronological split using macro F1 and accuracy.
4. [Industry-peer ablations](notebooks/06_industry_peer_ablations.ipynb) compare adding peer features on day one, day two, and both days. The November day-one preview scored 0.51120 on the public leaderboard.
5. [Final submission](notebooks/06_industry_day1_final_zip.ipynb) fits and exports the selected model for all four forecast dates.

## Final submission workflow

The final entry fits a separate class-balanced histogram gradient booster for each forecast date. November 12 and December 10 use 18 inputs, including three industry-peer features. November 13 and December 11 use the 15 original inputs. The classifier predicts `1` when its estimated probability of an up day is strictly above 0.50.

Use `data/stock_industry_yahoo.csv` from the original build. Both day-one fits use the Yahoo profiles retrieved December 9, 2026. Their availability by November 11 is unverified, so the November industry-peer result is retrospective. The November and December prices and training labels stop at their respective forecast cutoffs.

1. Select the course kernel with NumPy 1.26.4, pandas 2.2.3, SciPy 1.13.1, scikit-learn 1.5.2, joblib 1.4.2, and threadpoolctl 3.5.0.
2. In [the final submission notebook](notebooks/06_industry_day1_final_zip.ipynb), run the first four code cells, then **Four-date submission with industry peers on day one**. It fits four models and writes the CSV, fitted pipelines, and frozen inputs to a new folder under `submission_bundle/`.
3. Use the exact CSV from that folder for the selected Kaggle upload. Place the completed report at `reports/notebook06_final/LyaLi_ml_FP_report.pdf`. Run **Package and verify this notebook's ZIP**. The archive stores the report as `report.pdf`, and the notebook verifies that a fresh extraction reproduces the staged CSV byte for byte.

For manual verification, put the supplied December `test.csv` beside `predict.py` in the extracted ZIP and run the following command from that directory. The bundle includes the November IDs in `data/valid.csv`, so the script emits both splits.

```text
python predict.py --data-dir data --model-dir artifacts --test-file test.csv --output submission_reproduced.csv
```

Git ignores generated features, reports, and `submission_bundle/`. These files are local to the build and are absent from a fresh clone.

## Competition rules

| Split      | Prediction dates      | Information cutoff for both dates             |
| ---------- | --------------------- | --------------------------------------------- |
| Validation | November 12–13, 2026 | November 11, 2026                             |
| Test       | December 10–11, 2026 | December 9, 2026 at 15:00 China Standard Time |

`submission.csv` combines both splits and contains 2,000 data rows with exactly `id,prediction`. Macro F1 determines ranking, accuracy breaks ties, and the course grade has a separate accuracy gate above 50%.

The course ZIP includes the same CSV, `predict.py`, fitted `artifacts/` (up to 20 MiB), frozen `data/` (up to 10 MiB), and an English `report.pdf` (up to three pages). The script must reproduce every submitted label offline on a CPU without refitting.
