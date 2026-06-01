"""
Earthquake Prediction Pipeline — CLI Runner
=============================================
Command-line interface for running the full earthquake prediction pipeline
without the web dashboard.

Usage:
    python pipeline.py --start 2000-01-01 --end 2025-12-31 --min-mag 4.0
    python pipeline.py --csv query_india_EDA_ready.csv
    python pipeline.py --help
"""

import argparse
import logging
import sys
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")

sys.path.insert(0, ".")

from config import (
    RANDOM_STATE, DEFAULT_MIN_MAGNITUDE,
    SIMULATION_START_YEAR, SIMULATION_END_YEAR,
    TEST_SIZE_REGRESSION, TEST_SIZE_CLASSIFICATION,
)
from data.usgs_api import fetch_earthquakes
from data.preprocessing import (
    parse_timestamps, build_features, build_classification_target,
    split_data, prepare_new_points,
)
from data.loader import load_csv
from models.evaluation import compare_models, results_to_json
from models.linear_family import train_linear_models
from models.svr_model import train_svr
from models.random_forest import train_rf
from models.gradient_boosting import train_hgb
from models.neural_net import train_mlp
from models.naive_bayes import train_gnb
from simulation.hotspot_grid import build_hotspot_grid
from simulation.monte_carlo import build_simulation_bricks, simulate_horizon
from simulation.scenario import inject_extreme_scenario


def print_header(text: str):
    """Print a formatted section header."""
    width = 60
    print(f"\n{'=' * width}")
    print(f"  {text}")
    print(f"{'=' * width}")


def run_pipeline(args):
    """Execute the full pipeline."""

    # =========================================================================
    # STEP 1: Load Data
    # =========================================================================
    print_header("STEP 1: Loading Data")

    if args.csv:
        logger.info("Loading from CSV: %s", args.csv)
        df = load_csv(args.csv)
    else:
        logger.info("Fetching from USGS API: %s to %s (min_mag=%.1f)",
                     args.start, args.end, args.min_mag)
        df = fetch_earthquakes(args.start, args.end, args.min_mag)

    df = parse_timestamps(df)
    print(f"  Loaded {len(df)} events.")
    print(f"  Date range: {df['timestamp'].min()} → {df['timestamp'].max()}")
    if "Mag" in df.columns:
        print(f"  Magnitude range: {df['Mag'].min():.1f} – {df['Mag'].max():.1f}")
    print(df.head())

    # =========================================================================
    # STEP 2: Feature Engineering
    # =========================================================================
    print_header("STEP 2: Feature Engineering")
    X, y = build_features(df)
    split = split_data(X, y, test_size=TEST_SIZE_REGRESSION)
    print(f"  Features: {list(X.columns)}")
    print(f"  Train: {split['X_train'].shape}, Test: {split['X_test'].shape}")

    # =========================================================================
    # STEP 3: Train Regression Models
    # =========================================================================
    all_results = []

    # Linear family
    print_header("STEP 3a: Linear Model Family")
    linear_out = train_linear_models(
        split["X_train"].copy(), split["X_test"].copy(),
        split["y_train"], split["y_test"],
    )
    all_results.extend(linear_out["results"])
    print(f"  Best linear: {linear_out['best_name']} (R²={linear_out['results'][0]['R2']:.4f})")

    # SVR
    print_header("STEP 3b: SVR")
    svr_out = train_svr(
        split["X_train"], split["X_test"],
        split["y_train"], split["y_test"],
        cv=split["cv"],
    )
    all_results.extend(svr_out["results"])
    print(f"  SVR R²={svr_out['results'][0]['R2']:.4f}, params={svr_out['best_params']}")

    # Random Forest
    print_header("STEP 3c: Random Forest")
    rf_out = train_rf(
        split["X_train"], split["X_test"],
        split["y_train"], split["y_test"],
        cv=split["cv"],
        do_tuning=not args.no_tuning,
    )
    all_results.append(rf_out["result"])
    print(f"  RF R²={rf_out['result']['R2']:.4f}")
    print(f"  Feature importances: {rf_out['feature_importances']}")

    # HistGradientBoosting
    print_header("STEP 3d: HistGradientBoosting")
    hgb_out = train_hgb(
        split["X_train"], split["X_test"],
        split["y_train"], split["y_test"],
        cv=split["cv"],
        do_tuning=not args.no_tuning,
    )
    all_results.append(hgb_out["result"])
    print(f"  HGB R²={hgb_out['result']['R2']:.4f}")

    # Neural Net
    print_header("STEP 3e: Neural Network (MLP)")
    mlp_out = train_mlp(
        split["X_train"], split["X_test"],
        split["y_train"], split["y_test"],
        cv=split["cv"],
        do_tuning=not args.no_tuning,
    )
    all_results.append(mlp_out["result"])
    print(f"  MLP R²={mlp_out['result']['R2']:.4f}")

    # =========================================================================
    # STEP 4: Classification (GNB)
    # =========================================================================
    print_header("STEP 4: Classification (GNB)")
    try:
        X_cls, y_cls = build_classification_target(df)
        split_cls = split_data(X_cls, y_cls, test_size=TEST_SIZE_CLASSIFICATION)
        gnb_out = train_gnb(
            split_cls["X_train"], split_cls["X_test"],
            split_cls["y_train"], split_cls["y_test"],
        )
        all_results.append(gnb_out["result"])
        print(f"  GNB Accuracy={gnb_out['result']['accuracy']:.4f}")
        print(f"  Confusion matrix:\n{np.array(gnb_out['result']['confusion_matrix'])}")
    except Exception as e:
        logger.warning("GNB training failed: %s", e)

    # =========================================================================
    # STEP 5: Model Comparison
    # =========================================================================
    print_header("STEP 5: Model Comparison")
    comparison = compare_models([r for r in all_results if "R2" in r])
    print(comparison.to_string(index=False))

    # =========================================================================
    # STEP 6: Predictions on Sample Points
    # =========================================================================
    print_header("STEP 6: Sample Predictions")
    sample_points = [
        {"Latitude": 23.42, "Longitude": 70.23, "Depth": 16.0, "Nst": 15},  # Bhuj
        {"Latitude": 32.10, "Longitude": 76.27, "Depth": 10.0, "Nst": 12},  # Kangra
        {"Latitude": 28.70, "Longitude": 77.10, "Depth": 25.0, "Nst": 40},  # Delhi
    ]
    points_df = prepare_new_points(sample_points)

    from models.linear_family import predict_new as linear_predict
    from models.svr_model import predict_new as svr_predict
    from models.random_forest import predict_new as rf_predict
    from models.gradient_boosting import predict_new as hgb_predict
    from models.neural_net import predict_new as mlp_predict

    print("  Location         | Linear  | SVR     | RF      | HGB     | MLP")
    print("  " + "-" * 72)

    locations = ["Bhuj", "Kangra", "Delhi NCR"]
    lp = linear_predict(linear_out["best_pipe"], linear_out["km"], points_df.copy())
    sp = svr_predict(svr_out["best_svr"], points_df)
    rp = rf_predict(rf_out["best_rf"], points_df)
    hp = hgb_predict(hgb_out["best_model"], points_df)
    mp = mlp_predict(mlp_out["best_model"], points_df)

    for i, loc in enumerate(locations):
        print(f"  {loc:<18} | {lp[i]:>6.2f}  | {sp[i]:>6.2f}  | {rp[i]:>6.2f}  | {hp[i]:>6.2f}  | {mp[i]:>6.2f}")

    # =========================================================================
    # STEP 7: Monte Carlo Simulation
    # =========================================================================
    if not args.no_sim:
        print_header("STEP 7: Monte Carlo Simulation")
        grid_df = build_hotspot_grid(df)
        sim_bricks = build_simulation_bricks(df, grid_df)

        depth_series = df["Depth"].dropna() if "Depth" in df.columns else None
        sim_df = simulate_horizon(
            args.sim_start, args.sim_end, sim_bricks,
            random_state=RANDOM_STATE, depth_series=depth_series,
        )

        # Inject scenario
        sim_df = inject_extreme_scenario(
            sim_df, num_events=1, mag_min=8.2, mag_max=8.4,
            target_years=[2032, 2033],
        )

        print(f"  Simulated {len(sim_df)} events over {args.sim_start}–{args.sim_end}.")
        yearly = sim_df.groupby("year").agg(
            count=("Mag", "size"),
            avg_mag=("Mag", "mean"),
            max_mag=("Mag", "max"),
        ).round(2)
        print(yearly.to_string())

        # Scenario events
        scenarios = sim_df[sim_df["scenario_id"] == 999]
        if not scenarios.empty:
            print(f"\n  ⚠️  Scenario Events:")
            for _, s in scenarios.iterrows():
                print(f"     Year {int(s['year'])}: Mw {s['Mag']:.2f} at ({s['Latitude']:.2f}°N, {s['Longitude']:.2f}°E)")

    # =========================================================================
    # DONE
    # =========================================================================
    print_header("PIPELINE COMPLETE")
    print("  ✅ All steps finished successfully.")
    print("  💡 Run `python3 app.py` to launch the interactive web dashboard at http://localhost:5050")


def main():
    parser = argparse.ArgumentParser(
        description="Earthquake Prediction Pipeline for the Indian Subcontinent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python pipeline.py --start 2000-01-01 --end 2025-12-31 --min-mag 4.0
  python pipeline.py --csv query_india_EDA_ready.csv
  python pipeline.py --start 2020-01-01 --end 2025-01-01 --no-tuning --no-sim
        """,
    )

    # Data source
    data_group = parser.add_mutually_exclusive_group()
    data_group.add_argument("--csv", type=str, default=None,
                            help="Path to CSV file (legacy format)")
    data_group.add_argument("--start", type=str, default="2000-01-01",
                            help="Start date for USGS API fetch (YYYY-MM-DD)")

    parser.add_argument("--end", type=str,
                        default=datetime.utcnow().strftime("%Y-%m-%d"),
                        help="End date for USGS API fetch (YYYY-MM-DD)")
    parser.add_argument("--min-mag", type=float, default=DEFAULT_MIN_MAGNITUDE,
                        help="Minimum magnitude filter")

    # Model options
    parser.add_argument("--no-tuning", action="store_true",
                        help="Skip hyperparameter tuning (faster)")

    # Simulation options
    parser.add_argument("--no-sim", action="store_true",
                        help="Skip Monte Carlo simulation")
    parser.add_argument("--sim-start", type=int, default=SIMULATION_START_YEAR,
                        help="Simulation start year")
    parser.add_argument("--sim-end", type=int, default=SIMULATION_END_YEAR,
                        help="Simulation end year")

    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
