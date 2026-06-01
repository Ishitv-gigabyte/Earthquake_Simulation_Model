"""
Earthquake Prediction Project — Central Configuration
=====================================================
All magic numbers, API endpoints, bounding boxes, and defaults live here.
"""

import numpy as np

# =============================================================================
# RANDOM STATE
# =============================================================================
RANDOM_STATE = 42

# =============================================================================
# USGS FDSNWS API
# =============================================================================
USGS_API_BASE = "https://earthquake.usgs.gov/fdsnws/event/1/query"
USGS_MAX_RESULTS = 20000  # API hard limit per request

# Indian Subcontinent bounding box (generous rectangle)
# Covers: India, Pakistan, Afghanistan, Nepal, Bhutan, Bangladesh,
#         Myanmar, Sri Lanka, Andaman Sea, parts of Iran/China/Thailand
BBOX = {
    "minlatitude": 2.0,
    "maxlatitude": 40.0,
    "minlongitude": 58.0,
    "maxlongitude": 100.0,
}

# Default query parameters
DEFAULT_MIN_MAGNITUDE = 2.5
DEFAULT_START_DATE = "2000-01-01"
DEFAULT_END_DATE = "2025-12-31"

# =============================================================================
# DATA / FEATURES
# =============================================================================
FEATURE_COLS = ["Latitude", "Longitude", "Depth", "Nst", "Depth_log"]
TARGET_COL = "Mag"

# Classification bins for magnitude categories
MAG_BINS = [0, 5, 6, 7, np.inf]
MAG_LABELS = ["Minor", "Moderate", "Strong", "Major"]

# =============================================================================
# TRAIN / TEST SPLIT
# =============================================================================
TEST_SIZE_REGRESSION = 0.20
TEST_SIZE_CLASSIFICATION = 0.30

# =============================================================================
# MODEL HYPERPARAMETERS
# =============================================================================

# Linear family
RIDGE_ALPHAS = np.logspace(-3, 3, 13)
LASSO_ALPHAS = np.logspace(-3, 1, 20)
ELASTICNET_L1_RATIOS = [0.2, 0.5, 0.8]
ELASTICNET_ALPHAS = np.logspace(-3, 1, 20)
LINEAR_MAX_ITER = 20000

# SVR
SVR_C_VALUES = [1, 10, 100]
SVR_GAMMA_VALUES = ["scale", "auto", 0.01]
SVR_EPSILON_VALUES = [0.1, 0.2]

# Random Forest
RF_N_ESTIMATORS = 300
RF_TUNING_PARAM_DIST = {
    "n_estimators": (300, 800),
    "max_depth": (6, 30),
    "min_samples_split": (2, 10),
    "min_samples_leaf": (1, 6),
    "max_features": ["sqrt", 0.7, 0.9, 1.0],
}
RF_TUNING_N_ITER = 25

# GNB
GNB_VAR_SMOOTHING = np.logspace(-12, -7, 6)

# KMeans region clustering
KMEANS_N_CLUSTERS = 6

# HistGradientBoosting
HGB_TUNING_N_ITER = 20
HGB_TUNING_PARAM_DIST = {
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "max_iter": (100, 500),
    "max_depth": (5, 20),
    "min_samples_leaf": (5, 30),
    "l2_regularization": [0.0, 0.1, 1.0, 5.0],
}

# Neural Network (MLP)
MLP_TUNING_N_ITER = 10
MLP_TUNING_PARAM_DIST = {
    "hidden_layer_sizes": [(64, 32), (128, 64), (64, 64, 32), (32, 16)],
    "alpha": [0.0001, 0.001, 0.01, 0.1],
    "learning_rate_init": [0.001, 0.01],
}

# =============================================================================
# SIMULATION
# =============================================================================
SIMULATION_START_YEAR = 2026
SIMULATION_END_YEAR = 2036
GRID_CELL_SIZE = 0.5
MIN_MAG_FOR_RATE = 4.5

# Extreme scenario defaults (Himalayan seismic gap)
SCENARIO_LAT_RANGE = (27.5, 29.0)
SCENARIO_LON_RANGE = (83.0, 86.0)
SCENARIO_MAG_RANGE = (8.0, 8.6)
SCENARIO_TARGET_YEARS = [2030, 2031, 2032, 2033, 2034, 2035]
SCENARIO_DEPTH = 15.0
SCENARIO_ID = 999

# =============================================================================
# MAP DEFAULTS
# =============================================================================
MAP_CENTER = [22.0, 78.0]  # Approximate center of India
MAP_ZOOM = 5

# =============================================================================
# FILE PATHS
# =============================================================================
LEGACY_CSV_PATH = "query_india_EDA_ready.csv"
