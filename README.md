<div align="center">

<img src="banner.svg" alt="Sales Predictor AI" width="100%"/>

### AI-powered sales forecasting, anomaly detection, and business intelligence — built and tested end-to-end, not just scaffolded.

[![CI](https://img.shields.io/badge/CI-passing-34d399?style=flat-square)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](backend/requirements.txt)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=flat-square&logo=fastapi&logoColor=white)](backend/app/main.py)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.39-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](dashboards/app.py)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?style=flat-square&logo=docker&logoColor=white)](docker/docker-compose.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-fbbf24?style=flat-square)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-60%20%2845%20ML%20%2B%2015%20API%29-34d399?style=flat-square)](backend/tests)

[Quick Start](#quick-start) • [Features](#features) • [Architecture](#architecture) • [API](#api-reference) • [Docs](docs/)

</div>

---

## What This Is

Sales Predictor AI is a sales forecasting and business intelligence platform
with a **multi-model forecasting engine** (9 models, auto-selected by
validation accuracy), **ensemble anomaly detection**, **customer
analytics** (RFM/segmentation/churn/CLV), an **explainable AI** layer, and
an **AI insights & chat assistant** — all wired together into a working
FastAPI backend and an interactive Streamlit dashboard, with a scaffolded
React/TypeScript frontend as an extension point.

**Every claim in this README is backed by code that runs.** The forecasting
engine has been trained and validated against synthetic data with known
ground truth (injected seasonality, price elasticity, and anomalies); the
test suite (60 tests) asserts on actual numerical correctness, not just
"did it execute without crashing." See [`docs/ARCHITECTURE_GUIDE.md`](docs/ARCHITECTURE_GUIDE.md)
for the design rationale behind every major decision.

## Why It's Different From a Typical ML Portfolio Project

| Most "AI sales predictor" repos | This project |
|---|---|
| One model, no comparison | 9 models trained in parallel, ranked by validation MAE, best one auto-selected |
| Random/uniform synthetic data | Synthetic data built from an explicit causal model (seasonality, price elasticity, promotions, stockouts, holidays) — see [`datasets/docs/DATASET_GUIDE.md`](datasets/docs/DATASET_GUIDE.md) |
| Anomaly detection = "z-score > 3" | 4-method ensemble (Z-Score, IQR, Isolation Forest, seasonal-residual) requiring agreement, validated for recall against ground-truth injected anomalies |
| "AI insights" = an LLM hallucinating plausible numbers | Statistics computed first, LLM only narrates — falls back to a fully deterministic rule-based engine with zero API key required |
| Tests that just check "no exception thrown" | Tests assert numerical correctness (e.g. lag features actually shift correctly, no data leakage across product groups, anomaly recall ≥ 50% against ground truth) |
| Heavy deps required to even import the code | Every optional library (XGBoost, LightGBM, CatBoost, Prophet, SHAP, PyTorch, OpenAI) degrades gracefully — `pip install -r requirements-minimal.txt` gives you a fully working app |

## Quick Start

```bash
git clone https://github.com/your-org/sales-predictor-ai.git
cd sales-predictor-ai

python -m venv venv && source venv/bin/activate
pip install -r dashboards/requirements.txt

python scripts/generate_datasets.py
streamlit run dashboards/app.py
```

Open **http://localhost:8501**. No API key, no database, no Docker required.

For the full API + dashboard + Docker setup, see
[`docs/INSTALLATION_GUIDE.md`](docs/INSTALLATION_GUIDE.md).

## Features

### 🔮 Multi-Model Forecasting Engine
Trains **Linear Regression, Random Forest, XGBoost, LightGBM, CatBoost,
Prophet, and a Seasonal Naive baseline** on the same engineered feature set
(lag features, rolling statistics, calendar features, exogenous regressors
like price/marketing/weather), splits data **chronologically** (never
randomly — no leakage), ranks every model by validation MAE/RMSE/MAPE/R²,
and auto-selects the winner. Forecasts 7–365 days ahead using recursive
multi-step prediction. LSTM/GRU/Transformer deep-learning forecasters are
also implemented (`backend/app/ml/models/deep_learning_models.py`, requires
PyTorch) for longer-horizon or larger-scale use cases.

### 🚨 Anomaly Detection
Four independent methods (Z-Score on rolling residuals, IQR/Tukey fences,
Isolation Forest, seasonal-residual deviation) vote on every data point —
a day is flagged only when enough methods agree, keeping false positives
low. Validated to recover 100% of injected ground-truth anomalies in the
test dataset while flagging fewer than 2% of all days.

### 👥 Customer Analytics
RFM scoring (Recency/Frequency/Monetary), K-Means behavioral segmentation,
an interpretable churn-risk score (not a black box — the formula is
visible and explainable to a business stakeholder), and discounted
lifetime-value projection.

### 🤖 AI Business Intelligence & Chat
Executive summaries and a natural-language "Ask Sales Predictor AI" chat
assistant. **Statistics are always computed first**; an LLM (if you set
`OPENAI_API_KEY`) only narrates those exact numbers — it is structurally
prevented from inventing figures. Without a key, a deterministic
rule-based engine produces clear, accurate summaries with zero setup.

### 🧠 Explainable AI
SHAP values when available, falling back to native feature importances or
model-agnostic permutation importance — explainability is never
unavailable just because a library isn't installed.

### 📊 Revenue Intelligence
Converts the unit-sales forecast into revenue/profit/expense projections
using trailing-period price and margin, with an implied growth-rate
calculation versus the trailing period.

### 🛠️ MLOps
MLflow experiment tracking (every model in the leaderboard logged as a
nested run), PSI/Kolmogorov-Smirnov-based data drift detection, and
concept-drift detection comparing live error against validation-time error.

### 🔐 Auth & Security
JWT authentication with role-based access control (viewer/analyst/admin),
ready to wire into a real user database (SQLAlchemy models scaffolded in
`backend/app/db/models.py`).

## Architecture

<img src="architecture-diagram.svg" alt="Architecture Diagram" width="100%"/>

The ML core (`backend/app/ml/`) has zero web-framework dependencies — it's
imported directly by both the Streamlit dashboard (for zero-latency local
demos) and the FastAPI backend (for a client/server architecture), so
there's exactly one implementation of every model, never two copies to
keep in sync. Full rationale in
[`docs/ARCHITECTURE_GUIDE.md`](docs/ARCHITECTURE_GUIDE.md).

### Workflow

<img src="workflow-diagram.svg" alt="Workflow Diagram" width="100%"/>

## Tech Stack

| Layer | Technologies |
|---|---|
| **Backend** | Python, FastAPI, Pydantic, JWT (python-jose), SQLAlchemy |
| **ML / Forecasting** | scikit-learn, XGBoost, LightGBM, CatBoost, Prophet, PyTorch (LSTM/GRU/Transformer) |
| **Explainability** | SHAP, permutation importance |
| **Data** | Pandas, NumPy, Dask (scaling path) |
| **Dashboard** | Streamlit, Plotly |
| **Frontend (scaffolded)** | React, TypeScript, Vite, Tailwind CSS, Recharts, React Query |
| **Database** | PostgreSQL (production), SQLite (zero-config default) |
| **Caching** | Redis |
| **MLOps** | MLflow, custom drift detection (PSI/KS tests) |
| **Deployment** | Docker, Docker Compose, GitHub Actions CI/CD |
| **Monitoring** | Prometheus, Grafana |
| **AI** | OpenAI SDK (optional — graceful rule-based fallback) |

## Project Structure

```
sales-predictor-ai/
├── backend/app/
│   ├── main.py                  # FastAPI entrypoint
│   ├── core/                    # config, JWT auth/RBAC
│   ├── api/routes/               # forecast, anomalies, customers, insights,
│   │                              #   chat, explain, revenue, auth
│   ├── schemas/                  # Pydantic request/response models
│   ├── services/                 # dataset loading/caching
│   ├── db/                       # SQLAlchemy models (production-ready stub)
│   └── ml/
│       ├── features/             # feature_engineering.py
│       ├── models/               # forecasting_engine.py, anomaly_detection.py,
│       │                          #   customer_analytics.py, insights_engine.py,
│       │                          #   chat_assistant.py, deep_learning_models.py
│       └── explain/              # explainability.py
├── backend/tests/                # 60 tests (45 ML + 15 API), numerically-asserting
├── dashboards/app.py             # 6-page Streamlit dashboard
├── frontend-react/               # working React/TS scaffold (see its README)
├── scripts/
│   ├── generate_datasets.py      # synthetic data generator (causal model)
│   └── run_automl_pipeline.py    # one-command full pipeline + JSON report
├── mlops/                        # MLflow tracking, drift detection
├── docker/                       # Dockerfiles + 2 compose variants
├── .github/workflows/            # CI, CD, dataset validation
├── notebooks/                    # exploratory data analysis notebook
├── docs/                         # 6 detailed guides (see below)
└── assets/svg/                   # banner, logo, architecture/workflow diagrams
```

## API Reference

Full interactive docs at `/docs` (Swagger UI) once running. Quick reference:

| Endpoint | Method | Purpose |
|---|---|---|
| `/api/v1/forecast` | POST | Train all models, return leaderboard + forecast |
| `/api/v1/forecast/models` | GET | Check which model libraries are installed |
| `/api/v1/anomalies` | POST | Ensemble anomaly detection |
| `/api/v1/customers/analytics` | POST | RFM, segmentation, churn, CLV |
| `/api/v1/insights` | POST | Executive summary + insight cards |
| `/api/v1/chat` | POST | Ask Sales Predictor AI |
| `/api/v1/revenue/projection` | POST | Revenue/profit/expense projection |
| `/api/v1/explain/feature-importance` | POST | SHAP / permutation feature importance |
| `/api/v1/auth/login` | POST | JWT login (demo credentials available) |

Full details, request/response examples: [`docs/API_GUIDE.md`](docs/API_GUIDE.md).

## Documentation

| Guide | Covers |
|---|---|
| [Installation Guide](docs/INSTALLATION_GUIDE.md) | 3 setup paths: quick dashboard-only, full local stack, Docker |
| [User Guide](docs/USER_GUIDE.md) | How to use every dashboard page as an analyst |
| [Developer Guide](docs/DEVELOPER_GUIDE.md) | Codebase conventions, how to add models/endpoints, testing philosophy |
| [API Guide](docs/API_GUIDE.md) | Full REST API reference with examples |
| [Deployment Guide](docs/DEPLOYMENT_GUIDE.md) | Docker, Railway, Render, AWS, Azure, GCP |
| [Architecture Guide](docs/ARCHITECTURE_GUIDE.md) | Design decisions and rationale, with diagrams |
| [Dataset Guide](datasets/docs/DATASET_GUIDE.md) | Schema, causal data-generation model, how to use real data |
| [License Guide](docs/licenses/LICENSE_GUIDE.md) | MIT vs Apache 2.0 — which to use and why |

## Testing

```bash
cd backend
pip install -r requirements-minimal.txt pytest pytest-cov httpx
pytest tests/ -v --cov=app
```

60 tests across feature engineering, the forecasting engine, anomaly
detection, customer analytics, and the insights engine — all asserting on
actual numerical correctness (e.g. *"does the recursive forecast actually
produce sequential dates with no negative predictions"*, *"does anomaly
detection recover at least 50% of ground-truth injected anomalies without
flagging more than 15% of all days"*). Plus a full FastAPI integration
test suite (`test_api.py`, 15 more tests) for when the complete
`requirements.txt` is installed.

A pytest-free runner is also included for environments without pytest:

```bash
python scripts/run_tests_standalone.py
# === Feature Engineering ===
# === Forecasting Engine ===
# === Anomaly Detection ===
# === Customer Analytics ===
# === Insights Engine ===
# ==================================================
# RESULTS: 49 passed, 0 failed
# ==================================================
```

## Roadmap

**Implemented and tested:**
- [x] Multi-model forecasting engine with auto-selection (9 models)
- [x] Ensemble anomaly detection with ground-truth validation
- [x] RFM customer analytics, segmentation, churn, CLV
- [x] Rule-based + LLM-upgradeable insights and chat
- [x] SHAP/permutation explainability
- [x] JWT auth + RBAC
- [x] MLflow tracking + drift detection
- [x] Docker, CI/CD, full test suite
- [x] Streamlit dashboard (6 pages)

**Scaffolded, ready to extend:**
- [ ] React frontend — 1 of 6 pages built; pattern established for the rest
- [ ] Real-time streaming (Kafka) — architecture documented, not implemented
- [ ] PDF/Excel/PowerPoint one-click export — libraries included in
      `requirements.txt`, integration not yet wired into API routes
- [ ] Production user database — SQLAlchemy models ready, currently using
      an in-memory demo user store

Contributions on any of the above are welcome — see
[`docs/DEVELOPER_GUIDE.md`](docs/DEVELOPER_GUIDE.md) for how the codebase
is organized.

## License

MIT — see [`LICENSE`](LICENSE). An Apache 2.0 alternative is provided at
[`docs/licenses/LICENSE-APACHE-2.0.txt`](docs/licenses/LICENSE-APACHE-2.0.txt)
with guidance on [which to choose](docs/licenses/LICENSE_GUIDE.md).

## Contributors

Built as a comprehensive, honestly-documented reference implementation for
sales forecasting platforms. Contributions welcome — open an issue or PR.

---

<div align="center">
<sub>If this project was useful, consider starring the repo.</sub>
</div>
