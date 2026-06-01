"""
Earthquake Prediction Dashboard — Flask Application
=====================================================
Web dashboard with API endpoints for data fetching, model training,
simulation, and interactive map visualization.
"""

import json
import logging
import sys
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

# Suppress sklearn/numpy warnings in production
warnings.filterwarnings("ignore")

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("earthquake_app")

# Add project root to path
sys.path.insert(0, ".")

from config import (
    RANDOM_STATE, BBOX, DEFAULT_MIN_MAGNITUDE,
    SIMULATION_START_YEAR, SIMULATION_END_YEAR,
    TEST_SIZE_REGRESSION, TEST_SIZE_CLASSIFICATION,
)
from data.usgs_api import fetch_earthquakes, get_available_date_range
from data.preprocessing import (
    parse_timestamps, build_features, build_classification_target,
    split_data, prepare_new_points,
)
from data.loader import load_csv
from models.evaluation import results_to_json, compare_models
from models.linear_family import train_linear_models, predict_new as linear_predict
from models.svr_model import train_svr, predict_new as svr_predict
from models.random_forest import train_rf, predict_new as rf_predict
from models.naive_bayes import train_gnb, predict_new as gnb_predict
from models.gradient_boosting import train_hgb, predict_new as hgb_predict
from models.neural_net import train_mlp, predict_new as mlp_predict
from simulation.hotspot_grid import build_hotspot_grid, grid_to_geojson
from simulation.monte_carlo import (
    build_simulation_bricks, simulate_horizon, simulation_to_geojson,
)
from simulation.scenario import inject_extreme_scenario

# =============================================================================
# APP STATE (in-memory store for the current session)
# =============================================================================

app = Flask(__name__)

state = {
    "df": None,               # raw earthquake DataFrame
    "data_source": None,      # "api" or "csv"
    "data_stats": None,       # summary stats
    "model_results": None,    # trained model results
    "trained_models": {},     # fitted model objects
    "grid_df": None,          # hotspot grid
    "sim_df": None,           # simulation results
    "sim_bricks": None,       # simulation bricks
}


# =============================================================================
# HELPERS
# =============================================================================

def _compute_stats(df: pd.DataFrame) -> dict:
    """Compute summary statistics for the loaded dataset."""
    stats = {
        "total_events": len(df),
        "columns": df.columns.tolist(),
    }
    if "Mag" in df.columns:
        stats["mag_min"] = round(float(df["Mag"].min()), 2)
        stats["mag_max"] = round(float(df["Mag"].max()), 2)
        stats["mag_mean"] = round(float(df["Mag"].mean()), 2)
    if "Depth" in df.columns:
        stats["depth_min"] = round(float(df["Depth"].min()), 2)
        stats["depth_max"] = round(float(df["Depth"].max()), 2)
    if "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], errors="coerce").dropna()
        if len(ts) > 0:
            stats["date_min"] = ts.min().strftime("%Y-%m-%d")
            stats["date_max"] = ts.max().strftime("%Y-%m-%d")
    if "Latitude" in df.columns:
        stats["lat_min"] = round(float(df["Latitude"].min()), 2)
        stats["lat_max"] = round(float(df["Latitude"].max()), 2)
    if "Longitude" in df.columns:
        stats["lon_min"] = round(float(df["Longitude"].min()), 2)
        stats["lon_max"] = round(float(df["Longitude"].max()), 2)

    # Magnitude distribution
    if "Mag" in df.columns:
        bins = [0, 3, 4, 5, 6, 7, 8, 10]
        labels = ["<3", "3-4", "4-5", "5-6", "6-7", "7-8", "8+"]
        cats = pd.cut(df["Mag"], bins=bins, labels=labels, right=False)
        stats["mag_distribution"] = cats.value_counts().sort_index().to_dict()

    return stats


# =============================================================================
# ROUTES — Pages
# =============================================================================

@app.route("/")
def index():
    """Serve the main dashboard."""
    return render_template("index.html")


# =============================================================================
# ROUTES — Data API
# =============================================================================

@app.route("/api/fetch", methods=["POST"])
def api_fetch():
    """Fetch earthquake data from USGS API for a date range."""
    try:
        data = request.get_json()
        start_date = data.get("start_date", "2000-01-01")
        end_date = data.get("end_date", datetime.utcnow().strftime("%Y-%m-%d"))
        min_magnitude = float(data.get("min_magnitude", DEFAULT_MIN_MAGNITUDE))

        logger.info("Fetching data: %s to %s, min_mag=%.1f", start_date, end_date, min_magnitude)

        df = fetch_earthquakes(start_date, end_date, min_magnitude)
        df = parse_timestamps(df)

        state["df"] = df
        state["data_source"] = "api"
        state["data_stats"] = _compute_stats(df)
        # Reset downstream state
        state["model_results"] = None
        state["trained_models"] = {}
        state["grid_df"] = None
        state["sim_df"] = None

        return jsonify({
            "status": "ok",
            "message": f"Fetched {len(df)} events from USGS.",
            "stats": state["data_stats"],
        })

    except Exception as e:
        logger.exception("Error fetching data")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/load_csv", methods=["POST"])
def api_load_csv():
    """Load data from the legacy CSV file."""
    try:
        data = request.get_json() or {}
        path = data.get("path", None)

        df = load_csv(path)
        df = parse_timestamps(df)

        state["df"] = df
        state["data_source"] = "csv"
        state["data_stats"] = _compute_stats(df)
        state["model_results"] = None
        state["trained_models"] = {}
        state["grid_df"] = None
        state["sim_df"] = None

        return jsonify({
            "status": "ok",
            "message": f"Loaded {len(df)} events from CSV.",
            "stats": state["data_stats"],
        })

    except Exception as e:
        logger.exception("Error loading CSV")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/data/summary", methods=["GET"])
def api_data_summary():
    """Get current dataset statistics."""
    if state["df"] is None:
        return jsonify({"status": "no_data", "message": "No data loaded yet."})

    return jsonify({
        "status": "ok",
        "source": state["data_source"],
        "stats": state["data_stats"],
    })


@app.route("/api/data/events", methods=["GET"])
def api_data_events():
    """Get earthquake events as GeoJSON for the map."""
    if state["df"] is None:
        return jsonify({"status": "no_data", "message": "No data loaded yet."})

    df = state["df"]
    # Limit to prevent massive responses
    limit = int(request.args.get("limit", 5000))
    if len(df) > limit:
        df = df.nlargest(limit, "Mag")

    features = []
    for _, row in df.iterrows():
        if pd.isna(row.get("Latitude")) or pd.isna(row.get("Longitude")):
            continue
        props = {
            "mag": round(float(row["Mag"]), 2) if pd.notna(row.get("Mag")) else None,
            "depth": round(float(row["Depth"]), 1) if pd.notna(row.get("Depth")) else None,
        }
        if "Place" in row and pd.notna(row.get("Place")):
            props["place"] = str(row["Place"])
        if "timestamp" in row and pd.notna(row.get("timestamp")):
            props["time"] = str(row["timestamp"])

        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [float(row["Longitude"]), float(row["Latitude"])],
            },
            "properties": props,
        })

    return jsonify({
        "type": "FeatureCollection",
        "features": features,
    })


# =============================================================================
# ROUTES — Models API
# =============================================================================

@app.route("/api/models/train", methods=["POST"])
def api_train_models():
    """Train all models on the current dataset."""
    if state["df"] is None:
        return jsonify({"status": "error", "message": "No data loaded. Fetch data first."}), 400

    try:
        df = state["df"]
        all_results = []

        # --- Regression models ---
        logger.info("Building regression features...")
        X, y = build_features(df)
        split = split_data(X, y, test_size=TEST_SIZE_REGRESSION)

        # Linear family
        logger.info("Training linear models...")
        linear_out = train_linear_models(
            split["X_train"].copy(), split["X_test"].copy(),
            split["y_train"], split["y_test"],
        )
        state["trained_models"]["linear"] = linear_out
        all_results.extend(linear_out["results"])

        # SVR
        logger.info("Training SVR...")
        svr_out = train_svr(
            split["X_train"], split["X_test"],
            split["y_train"], split["y_test"],
            cv=split["cv"],
        )
        state["trained_models"]["svr"] = svr_out
        all_results.extend(svr_out["results"])

        # Random Forest
        logger.info("Training Random Forest...")
        rf_out = train_rf(
            split["X_train"], split["X_test"],
            split["y_train"], split["y_test"],
            cv=split["cv"],
        )
        state["trained_models"]["rf"] = rf_out
        all_results.append(rf_out["result"])

        # HistGradientBoosting
        logger.info("Training HistGradientBoosting...")
        hgb_out = train_hgb(
            split["X_train"], split["X_test"],
            split["y_train"], split["y_test"],
            cv=split["cv"],
        )
        state["trained_models"]["hgb"] = hgb_out
        all_results.append(hgb_out["result"])

        # Neural Net (MLP)
        logger.info("Training Neural Network...")
        mlp_out = train_mlp(
            split["X_train"], split["X_test"],
            split["y_train"], split["y_test"],
            cv=split["cv"],
        )
        state["trained_models"]["mlp"] = mlp_out
        all_results.append(mlp_out["result"])

        # --- Classification model (GNB) ---
        logger.info("Training GNB classifier...")
        try:
            X_cls, y_cls = build_classification_target(df)
            split_cls = split_data(X_cls, y_cls, test_size=TEST_SIZE_CLASSIFICATION)
            gnb_out = train_gnb(
                split_cls["X_train"], split_cls["X_test"],
                split_cls["y_train"], split_cls["y_test"],
            )
            state["trained_models"]["gnb"] = gnb_out
            all_results.append(gnb_out["result"])
        except Exception as e:
            logger.warning("GNB training failed: %s", e)

        state["model_results"] = results_to_json(all_results)

        # Feature importances
        feature_importances = {}
        if "rf" in state["trained_models"]:
            feature_importances["Random Forest"] = state["trained_models"]["rf"]["feature_importances"]
        if "svr" in state["trained_models"]:
            feature_importances["SVR (RF baseline)"] = state["trained_models"]["svr"]["feature_importances"]

        return jsonify({
            "status": "ok",
            "message": "All models trained successfully.",
            "results": state["model_results"],
            "feature_importances": feature_importances,
        })

    except Exception as e:
        logger.exception("Error training models")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/models/results", methods=["GET"])
def api_model_results():
    """Get model comparison results."""
    if state["model_results"] is None:
        return jsonify({"status": "no_results", "message": "No models trained yet."})

    return jsonify({
        "status": "ok",
        "results": state["model_results"],
    })


@app.route("/api/models/predict", methods=["POST"])
def api_predict():
    """Predict magnitude for custom lat/lon/depth using all trained models."""
    if not state["trained_models"]:
        return jsonify({"status": "error", "message": "No models trained yet."}), 400

    try:
        data = request.get_json()
        points = data.get("points", [])
        if not points:
            return jsonify({"status": "error", "message": "No points provided."}), 400

        points_df = prepare_new_points(points)
        predictions = {}

        # Linear family
        if "linear" in state["trained_models"]:
            lm = state["trained_models"]["linear"]
            try:
                preds = linear_predict(lm["best_pipe"], lm["km"], points_df.copy())
                predictions[lm["best_name"]] = [round(float(p), 3) for p in preds]
            except Exception as e:
                predictions["Linear (error)"] = str(e)

        # SVR
        if "svr" in state["trained_models"]:
            try:
                preds = svr_predict(state["trained_models"]["svr"]["best_svr"], points_df)
                predictions["SVR"] = [round(float(p), 3) for p in preds]
            except Exception as e:
                predictions["SVR (error)"] = str(e)

        # Random Forest
        if "rf" in state["trained_models"]:
            try:
                preds = rf_predict(state["trained_models"]["rf"]["best_rf"], points_df)
                predictions["Random Forest"] = [round(float(p), 3) for p in preds]
            except Exception as e:
                predictions["RF (error)"] = str(e)

        # HistGradientBoosting
        if "hgb" in state["trained_models"]:
            try:
                preds = hgb_predict(state["trained_models"]["hgb"]["best_model"], points_df)
                predictions["Gradient Boosting"] = [round(float(p), 3) for p in preds]
            except Exception as e:
                predictions["HGB (error)"] = str(e)

        # Neural Net (MLP)
        if "mlp" in state["trained_models"]:
            try:
                preds = mlp_predict(state["trained_models"]["mlp"]["best_model"], points_df)
                predictions["Neural Net (MLP)"] = [round(float(p), 3) for p in preds]
            except Exception as e:
                predictions["MLP (error)"] = str(e)

        # GNB (classification)
        if "gnb" in state["trained_models"]:
            try:
                cls_df = points_df[["Latitude", "Longitude", "Nst"]].copy()
                preds = gnb_predict(state["trained_models"]["gnb"]["best_gnb"], cls_df)
                predictions["GNB Category"] = list(preds)
            except Exception as e:
                predictions["GNB (error)"] = str(e)

        return jsonify({
            "status": "ok",
            "points": points,
            "predictions": predictions,
        })

    except Exception as e:
        logger.exception("Error predicting")
        return jsonify({"status": "error", "message": str(e)}), 500


# =============================================================================
# ROUTES — Simulation API
# =============================================================================

@app.route("/api/simulation/run", methods=["POST"])
def api_run_simulation():
    """Run Monte Carlo earthquake simulation."""
    if state["df"] is None:
        return jsonify({"status": "error", "message": "No data loaded."}), 400

    try:
        data = request.get_json() or {}
        start_year = int(data.get("start_year", SIMULATION_START_YEAR))
        end_year = int(data.get("end_year", SIMULATION_END_YEAR))

        df = state["df"]

        # Build hotspot grid
        logger.info("Building hotspot grid...")
        grid_df = build_hotspot_grid(df)
        state["grid_df"] = grid_df

        # Build simulation bricks
        logger.info("Building simulation bricks...")
        sim_bricks = build_simulation_bricks(df, grid_df)
        state["sim_bricks"] = sim_bricks

        # Run simulation
        logger.info("Running Monte Carlo simulation (%d–%d)...", start_year, end_year)
        depth_series = df["Depth"].dropna() if "Depth" in df.columns else None
        sim_df = simulate_horizon(
            start_year, end_year, sim_bricks,
            random_state=RANDOM_STATE, depth_series=depth_series,
        )
        state["sim_df"] = sim_df

        # Summary by year
        year_summary = (
            sim_df.groupby("year")
            .agg(count=("Mag", "size"), avg_mag=("Mag", "mean"), max_mag=("Mag", "max"))
            .reset_index()
        )
        year_summary = year_summary.round(2).to_dict("records")

        return jsonify({
            "status": "ok",
            "message": f"Simulated {len(sim_df)} events over {start_year}–{end_year}.",
            "total_events": len(sim_df),
            "year_summary": year_summary,
            "years": list(range(start_year, end_year + 1)),
        })

    except Exception as e:
        logger.exception("Error running simulation")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/simulation/scenario", methods=["POST"])
def api_inject_scenario():
    """Inject an extreme earthquake scenario."""
    if state["sim_df"] is None:
        return jsonify({"status": "error", "message": "Run simulation first."}), 400

    try:
        data = request.get_json() or {}
        num_events = int(data.get("num_events", 1))
        mag_min = float(data.get("mag_min", 8.0))
        mag_max = float(data.get("mag_max", 8.6))
        target_years = data.get("target_years", None)

        sim_df = inject_extreme_scenario(
            state["sim_df"],
            num_events=num_events,
            mag_min=mag_min,
            mag_max=mag_max,
            target_years=target_years,
            random_state=RANDOM_STATE,
        )
        state["sim_df"] = sim_df

        # Find scenario events
        scenarios = sim_df[sim_df["scenario_id"] == 999]
        scenario_list = []
        for _, row in scenarios.iterrows():
            scenario_list.append({
                "year": int(row["year"]),
                "lat": round(float(row["Latitude"]), 4),
                "lon": round(float(row["Longitude"]), 4),
                "mag": round(float(row["Mag"]), 2),
                "depth": float(row["Depth"]),
            })

        return jsonify({
            "status": "ok",
            "message": f"Injected {num_events} scenario event(s).",
            "scenarios": scenario_list,
        })

    except Exception as e:
        logger.exception("Error injecting scenario")
        return jsonify({"status": "error", "message": str(e)}), 500


# =============================================================================
# ROUTES — Map Data API
# =============================================================================

@app.route("/api/map/heatmap", methods=["GET"])
def api_heatmap():
    """Get hotspot grid as GeoJSON."""
    if state["grid_df"] is None:
        return jsonify({"status": "no_data", "message": "Run simulation first to build grid."})

    return jsonify(grid_to_geojson(state["grid_df"]))


@app.route("/api/map/simulation", methods=["GET"])
def api_simulation_map():
    """Get simulated events as GeoJSON, optionally filtered by year."""
    if state["sim_df"] is None:
        return jsonify({"status": "no_data", "message": "Run simulation first."})

    year = request.args.get("year", None)
    if year is not None:
        year = int(year)

    return jsonify(simulation_to_geojson(state["sim_df"], year))


@app.route("/api/date_range", methods=["GET"])
def api_date_range():
    """Get available date range from USGS."""
    return jsonify(get_available_date_range())


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    logger.info("Starting Earthquake Prediction Dashboard...")
    logger.info("Open http://localhost:5050 in your browser.")
    app.run(debug=True, port=5050, host="0.0.0.0")
