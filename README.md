# SeismoVision — Indian Subcontinent Earthquake Intelligence

A modular earthquake prediction and simulation pipeline with a beautiful web dashboard, powered by live USGS data, scikit-learn ML models, and Monte Carlo simulation.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![Flask](https://img.shields.io/badge/Flask-3.0+-green?style=flat-square&logo=flask)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?style=flat-square&logo=scikit-learn)

---

## Features

- **Live USGS API Integration** — Fetch real-time earthquake data for the Indian subcontinent and surrounding areas (Lat 2°–40°N, Lon 58°–100°E)
- **6 ML Models** — Ridge, Lasso, ElasticNet, Huber, SVR (RBF), Random Forest regressors + Gaussian Naive Bayes classifier
- **Monte Carlo Simulation** — Poisson-process based seismicity projection (2026–2036)
- **Scenario Injection** — Stress-test with "Great Earthquake" scenarios in the Himalayan Seismic Gap
- **Interactive Map** — Leaflet.js dark-themed map with event/heatmap/simulation layers
- **Premium UI** — Dark glassmorphism dashboard with Inter/JetBrains Mono fonts

---

## Quick Start

```bash
# Install dependencies
pip3 install -r requirements.txt

# Launch the web dashboard
python3 app.py
# → Open http://localhost:5050

# Or run the CLI pipeline
python3 pipeline.py --start 2000-01-01 --end 2025-12-31 --min-mag 4.0
```

---

## Project Structure

```
├── app.py                     # Flask web dashboard (15 API endpoints)
├── config.py                  # Centralized constants & hyperparameters
├── pipeline.py                # CLI pipeline runner
├── requirements.txt
│
├── data/
│   ├── usgs_api.py            # USGS FDSNWS API client
│   ├── preprocessing.py       # Feature engineering
│   └── loader.py              # Legacy CSV loader
│
├── models/
│   ├── evaluation.py          # Shared metrics (RMSE, R², F1)
│   ├── linear_family.py       # Ridge / Lasso / ElasticNet / Huber
│   ├── svr_model.py           # SVR + GridSearch
│   ├── random_forest.py       # RF + RandomizedSearch
│   └── naive_bayes.py         # GNB classifier
│
├── simulation/
│   ├── hotspot_grid.py        # Seismic density grid
│   ├── monte_carlo.py         # Poisson event simulation
│   └── scenario.py            # Extreme scenario injection
│
├── static/                    # CSS + JS for the dashboard
├── templates/                 # HTML template
└── Original_Files/            # Archived original notebook
```

---

## Data Source

All earthquake data is sourced from the [US Geological Survey (USGS)](https://earthquake.usgs.gov/) via their [FDSNWS Event API](https://earthquake.usgs.gov/fdsnws/event/1/).

**Bounding box** covers the Indian subcontinent and surrounding areas whose earthquake epicentres can impact India — including Pakistan, Afghanistan, Nepal, Bhutan, Bangladesh, Myanmar, Sri Lanka, and the Andaman Sea.

---

## CLI Usage

```bash
# Fetch from USGS and run full pipeline
python3 pipeline.py --start 2000-01-01 --end 2025-12-31 --min-mag 4.0

# Use local CSV instead
python3 pipeline.py --csv query_india_EDA_ready.csv

# Quick run (skip tuning + simulation)
python3 pipeline.py --no-tuning --no-sim
```

---

## License

MIT
