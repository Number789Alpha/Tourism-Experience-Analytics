# Tourism360 — Enterprise Tourism Intelligence & Experience Analytics Platform

**Live Dashboard:** [Launch Tourism360 on Streamlit Cloud](https://tourism-experience-analytics-yvzj2xdtq2g5v2rg5hvp6g.streamlit.app/) (`https://tourism-experience-analytics-yvzj2xdtq2g5v2rg5hvp6g.streamlit.app/`)  
**Project Title:** Tourism Experience Analytics: Classification, Prediction, and Recommendation System  
**Domain:** Tourism & Travel Analytics  
**Stack:** Python 3.11, Streamlit, SQLite / SQLAlchemy, Pandas, NumPy, Plotly, Scikit-Learn, LightGBM, SciPy, Statsmodels, OpenPyXL, ReportLab, Pytest.

---

## Executive Summary

**Tourism360** transforms the Tourism Experience Analytics dataset (52,930 historical attraction visits across 33,530 tourists from 153 origin countries spanning 2013–2022) into an enterprise-grade Business Intelligence, Predictive Machine Learning, Statistical Inference, and Personalized Recommendation platform.

The application serves two complementary stakeholder experiences:
1. **Management BI & Operational Governance**: Executive KPI scorecards vs. configurable targets, YoY/MoM trends, origin demographics, attraction popularity-vs-satisfaction quadrants, RFM-style engagement segmentation, visit mode affinity, anomaly monitoring, COVID-aware time-series forecasting, hypothesis testing, consultant insights, and a PDF/Excel/CSV Reporting Center.
2. **Tourist Prediction & Recommendation Studio**: Interactive Attraction Rating Predictor (Regression with 80% uncertainty bands), Visit Mode Classifier (with class probability distributions), and Personalized Attraction Recommender (Collaborative Filtering SVD, Content-Based Similarity, and Hybrid scoring).

---

## Key Dataset Findings & Engineering Safeguards

1. **Attraction Destination Alignment (`Item.AttractionCityId`)**:
   - Raw `Item.xlsx` uses `AttractionCityId` values `{1, 2, 3}` for **Bali**, **Malang (East Java)**, and **Yogyakarta** (Indonesia), whereas `City.xlsx` IDs `{1, 2, 3}` correspond to Cameroon/Chad cities.
   - `utils/data_cleaning.py` preserves raw IDs while resolving destination attributes accurately via `ITEM_DESTINATION_MAPPING` in `config/settings.py`.
2. **Origin Geography Authority (`User.CountryId`)**:
   - `6,044` users exhibit `User.CountryId != City.CountryId` in raw tables due to homonymous city names (e.g., Melbourne, London, Sydney). Tourism360 derives tourist origin country/region/continent strictly from `User.CountryId`, `User.RegionId`, and `User.ContinentId`.
3. **Extended Catalog Isolation (`Updated_Item.xlsx`)**:
   - `Updated_Item.xlsx` mirrors the 30 transacted attractions plus 1,668 synthetic catalog entries with `0` transactions. These are isolated in `dim_catalog_extended` (`has_transactions = False`) so they never distort popularity rankings or historical ratings.
4. **Leakage-Free ML & Deduplication**:
   - `3,722` exact 6-key duplicate transactions are flagged (`is_exact_duplicate`) and excluded from ML training/evaluation (`49,208` deduplicated visits).
   - Historical rating/count priors for Regression & Classification are computed strictly **Out-Of-Fold (5-fold OOF)** on training data (`models/preprocessing.py`).

---

## Project Structure

```text
Tourism Experiance Analytics/
├── app.py                          # Streamlit entrypoint & router
├── requirements.txt
├── README.md
├── .streamlit/config.toml
├── config/settings.py              # Paths, DB URI, mappings, default thresholds
├── database/
│   ├── connection.py               # SQLAlchemy engine & health checks
│   ├── schema.py                   # Star-schema warehouse builder
│   └── queries.py                  # Parameterized SQL queries & audit logger
├── utils/
│   ├── data_loader.py              # Read-only Excel ingestion & schema validation
│   ├── data_cleaning.py            # Cleaning pipeline & lineage logging
│   ├── validation.py               # Data quality scorecards & integrity audits
│   ├── export.py                   # PDF, multi-sheet Excel, Markdown & CSV exports
│   └── formatting.py               # Number/percent formatting helpers
├── analytics/
│   ├── eda.py                      # Executive KPIs, YoY/MoM & temporal trends
│   ├── tourism_analysis.py         # Origin demographics & visit-mode analytics
│   ├── attraction_analysis.py      # Popularity vs satisfaction quadrants
│   ├── customer_segmentation.py    # Repeat decomposition & engagement segments
│   ├── statistical_tests.py        # Descriptive stats & hypothesis testing
│   ├── forecasting.py              # Threshold alerts, anomalies & Holt-Winters forecast
│   └── insights_engine.py          # Structured Observation->Action insights
├── models/
│   ├── preprocessing.py            # Leakage-free OOF priors & sklearn ColumnTransformer
│   ├── evaluation.py               # Regression, Classification & Ranking (MAP@K) metrics
│   ├── regression.py               # 5-model Rating Regression suite
│   ├── classification.py           # 5-model Visit Mode Classification suite
│   └── recommendation.py           # CF (SVD), Content-Based & Hybrid recommender
├── components/                     # Theme CSS, sidebar, filters, KPI cards, charts
├── pages/                          # 14 modular dashboard & ML studio pages
└── tests/                          # Automated pytest validation suite
```

---

## Quickstart

```bash
# 1. Install dependencies (Python 3.11+)
pip install -r requirements.txt

# 2. (Optional) Rebuild SQL warehouse & retrain persisted ML artifacts
python -c "from database.schema import build_and_persist_warehouse; build_and_persist_warehouse()"

# 3. Run automated tests
pytest -v

# 4. Launch Tourism360 Streamlit application
streamlit run app.py
```

Configure an external SQLAlchemy database URI via `TOURISM360_DB_URI` if deploying beyond the default local SQLite warehouse (`data/processed/tourism360.db`).
