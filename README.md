# End-to-End Sales Forecasting & Demand Intelligence System

Week 3 & 4 Internship Project — Puskar

Predicts future product demand, detects unusual sales spikes/drops, segments
products by demand pattern, and presents everything through an interactive
Streamlit dashboard.

## Contents

| File / Folder | Purpose |
|---|---|
| `analysis.ipynb` | Full notebook covering Tasks 1–6: EDA, decomposition, SARIMA/Prophet/XGBoost forecasting, segment forecasting, anomaly detection, clustering |
| `app.py` | Streamlit dashboard (Task 7) — 4 pages |
| `train.csv` | The real Kaggle Superstore sales dataset (`rohitsahoo/sales-forecasting`), 9,800 rows |
| `requirements.txt` | Python dependencies |
| `artifacts/` | Metrics, forecasts, anomalies, and cluster tables saved by the notebook and loaded by the dashboard |
| `charts/` | All chart PNGs exported from the notebook |
| `summary.docx` | 2-page executive business report (Task 8) |
| `DEPLOYMENT.md` | Step-by-step Streamlit Community Cloud deployment guide |

## Note on date parsing

The Kaggle export stores dates as `DD/MM/YYYY` (day-first). Both
`analysis.ipynb` and `app.py` parse `Order Date` / `Ship Date` with
`dayfirst=True` explicitly — don't remove that, since pandas' default
guessing would silently swap day/month for any day ≤ 12 and corrupt a large
share of the dates without raising an error.

## Quickstart

```bash
pip install -r requirements.txt
jupyter notebook analysis.ipynb      # run all cells
streamlit run app.py                 # view the dashboard locally
```

See `DEPLOYMENT.md` for deploying the dashboard to Streamlit Community Cloud.

## Model comparison (on the real dataset)

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| SARIMA | ~19.2K | ~19.9K | ~20.5% |
| Prophet | ~20.3K | ~22.5K | ~21.9% |
| XGBoost | ~18.5K | ~20.5K | ~18.9% |

**Recommended for production: SARIMA** — lowest RMSE on the held-out 3-month
test window (RMSE penalizes large misses most, which matters most for
stocking decisions). XGBoost has the lowest MAE/MAPE, so it's a reasonable
second choice — re-run the comparison whenever the data refreshes, since the
best model can change as more history accumulates. Note the ~20% typical
error is higher than you'd see on a larger retailer dataset — this Superstore
dataset is relatively small (9,800 rows across 4 years), so month-to-month
noise is a bigger share of the signal.
