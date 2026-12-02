# Price Trend Classification and Interactive Alert Dashboard
**Vegetable and fruit price monitoring · San Francisco Public Market, Agusan del Sur**

Capstone Project 1 · BSIS · Agusan del Sur State University (ADSSU)
Interactive decision-support dashboard built with Python and Streamlit. It classifies the expected
next-week price direction of each commodity (**Rising / Stable / Falling**), raises rule-based
alerts, and recommends actions for the **MAO**, **Market Office** and **LPCC**.

![Dashboard wireframe](docs/wireframe.png)
*Illustrative wireframe: values are placeholders, not actual findings.*

## Quick start
```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
The app opens at http://localhost:8501 and loads `data/sf_veg_fruit_prices_clean.csv` automatically.
To analyse more weeks, replace that file or upload a CSV in the sidebar (same columns).

## Project structure
```
app.py                      Streamlit dashboard (all 6 modules)
requirements.txt            Python dependencies
README.md                   This file
data/sf_veg_fruit_prices_clean.csv   Cleaned DA Caraga Bantay Presyo records
docs/wireframe.png          Wireframe for Section 7 of the proposal
docs/make_wireframe.py      Script that regenerates the wireframe
```

## Required CSV columns
`date, commodity_group, commodity, low_price, high_price, prevailing_price, average_price, available`
(`specification`, `unit`, `market`, `province`, `source_file` are optional). Blank prices mean the commodity
was unavailable; they are treated as missing, never as zero.

## How the dashboard meets the Capstone 1 modules
| # | Required module | Tab | What it contains |
|---|---|---|---|
| 1 | Data Exploration | **1 · Data Exploration** | Dataset overview and preview, summary statistics by group, price distribution (histogram, box plot), group trend, **missing-value analysis** (per-column table and availability heatmap), modelling eligibility, progress toward the 26-week target |
| 2 | Data Mining Analysis | **2 · Data Mining** | Logistic Regression, Decision Tree, Random Forest plus a majority-class baseline; chronological train/test split; accuracy, precision, recall, F1-score, confusion matrices; feature importance |
| 3 | Interactive Visualization | **3 · Visualization** | Sidebar filters (measure, group, commodity, date range), multi-commodity trend comparison with Low–High band, latest-price bars, week-to-week change heatmap, drill-down from group to commodity to raw records |
| 4 | Interpretation and Insights | **4 · Insights** | Auto-generated plain-language findings (top rise/fall, volatility, model vs baseline, predicted trend mix), guide on how to read results, prediction table with confidence |
| 5 | Decision Support | **5 · Decision Support** | **Price Watch**: priority score (High/Medium/Low/Normal), alert types, responsible office, recommended action, action list per office |
| 6 | Reporting | **6 · Reporting** | Downloads: HTML summary report (print to PDF), Excel workbook (Price Watch, Predictions, Model metrics, Insights, data), CSV |

## Method summary
* **Label:** change in the selected price (default *Prevailing*) from one monitoring record to the next.
  Above +5% = Rising, below −5% = Falling, otherwise Stable (threshold adjustable in the sidebar).
* **Predictors:** current price, change vs previous record, price relative to the commodity's own history,
  availability rate, stall price spread (High − Low) ÷ price, days between records, commodity group.
* **Models:** Logistic Regression (baseline), Decision Tree, Random Forest. The best model by weighted F1-score
  is used for next-week predictions. Commodities priced in fewer than 80% of dates (adjustable) are excluded
  from modelling and kept for descriptive analysis only.
* **Validation:** chronological split (latest dates held out); no random shuffling, so no future data leaks into training.
* **Alert rules (Price Watch):** price spike/drop beyond ±15%, predicted Rising (extra point if confidence ≥ 60%),
  stall price gap ≥ 50%, commodity unavailable at the latest monitoring. Points are summed into a priority level.
  Thresholds are adjustable in the sidebar and should be validated with the MAO/LPCC.

## Important limitations (please read before presenting)
* The included sample CSV has only **4 monitoring dates** (2025‑05‑06, 07‑07, 07‑18, 07‑23), with irregular gaps
  between them, and **160 rows (40 commodities × 4 dates)**, of which 56 have no price. That leaves roughly 40 labelled
  records and a 20-record test set, so the model metrics shown are **not reliable results**; the models may not even beat
  the baseline. The dashboard flags this automatically.
* The proposal targets **at least 26 weekly forms**. Once these are added to `data/`, retrain simply by rerunning the app.
* Do **not** present sample-data outputs as findings of the study (Capstone 1 guideline: no hypothetical results as actual findings).
* Predictions are decision-support indicators, not guarantees; field verification by the MAO is still required.

## Deploying (optional)
Push this folder to GitHub and deploy on **Streamlit Community Cloud** with `app.py` as the entry point.

## Data source
Department of Agriculture (DA) Caraga, Bantay Presyo, *Retail Price of Selected Agri-Fishery Commodities*,
San Francisco Public Market, Agusan del Sur. Confirm permission to use the data for academic purposes with the MAO and DA Caraga.
