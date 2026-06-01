# Generated from: Final_Code.ipynb
# Converted at: 2026-01-19T18:02:58.029Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

# ===============================
# 1) Imports & display config
# ===============================
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Optional: nicer table display if running in Colab
try:
    from google.colab import data_table  # type: ignore
    data_table.enable_dataframe_formatter()
except Exception:
    pd.set_option("display.max_rows", 60)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", None)

# ===============================
# 2) Load data
# ===============================
CSV_PATH = "query_india_EDA_ready.csv"  # adjust if needed
df = pd.read_csv(CSV_PATH)

# Quick peek
display(df.head())
print(df.info())

# ===============================
# 3) Robust timestamp construction
#    - tolerates YYYY/MM/DD or YYYY-MM-DD in Date column
#    - tolerates HH:MM, HH:MM:SS, HH:MM:SS.sss in Time column
# ===============================
date_str = (
    df["Date(YYYY/MM/DD)"].astype(str).str.strip().str.replace("-", "/", regex=False)
    + " "
    + df["Time"].astype(str).str.strip()
)

# First pass: mixed-format parser (Pandas 2.0+)
ts = pd.to_datetime(date_str, errors="coerce", format="mixed")

# Fallback formats for any still-unparsed rows
mask = ts.isna()
if mask.any():
    for fmt in [
        "%Y/%m/%d %H:%M:%S.%f",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%Y-%m-%d %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
    ]:
        ts.loc[mask] = pd.to_datetime(date_str[mask], errors="coerce", format=fmt)
        mask = ts.isna()
        if not mask.any():
            break

df["timestamp"] = ts
df = (
    df.dropna(subset=["timestamp"])
      .sort_values("timestamp")
      .reset_index(drop=True)
)

# If you want a time index later:
# df = df.set_index("timestamp")

print("\nAfter timestamp parsing/cleaning:")
print(df[["Date(YYYY/MM/DD)", "Time", "timestamp"]].head())

# ===============================
# 4) Optional: persist a clean copy
#    (Disable by default to avoid heavy I/O in notebooks)
# ===============================
SAVE_CLEAN_EXCEL = False
if SAVE_CLEAN_EXCEL:
    df.to_excel("Earthquake_data_processed.xlsx", index=False)
    print("Saved: Earthquake_data_processed.xlsx")

# ===============================
# 5) Feature matrix (X) and target (y)
# ===============================
feature_cols = ["Latitude", "Longitude", "Depth"]
X = df[feature_cols].copy()

# Add station count if present else fill with 0
X["Nst"] = df["Nst"].fillna(0) if "Nst" in df.columns else 0

# Target (ensure numeric)
y = pd.to_numeric(df["Mag"], errors="coerce")
valid = y.notna()
X, y = X.loc[valid].reset_index(drop=True), y.loc[valid].reset_index(drop=True)

# ===============================
# 6) Train/test split
#    Prefer time-aware split if data is time-ordered.
# ===============================
is_time_ordered = df["timestamp"].is_monotonic_increasing
test_size = 0.2

if is_time_ordered:
    split_idx = int(len(X) * (1 - test_size))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

print(f"\nShapes → X_train: {X_train.shape}, X_test: {X_test.shape}, y_train: {y_train.shape}, y_test: {y_test.shape}")
print("Columns in X:", X.columns.tolist())


# ============================================
# Linear-model family: Ridge / Lasso / ElasticNet / Huber
# ============================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV, LassoCV, ElasticNetCV, HuberRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.cluster import KMeans

RANDOM_STATE = 42

# --- Compatibility helper for RMSE on old/new sklearn ---
def _rmse(y_true, y_pred):
    """Return RMSE; works on both old and new sklearn."""
    try:
        return mean_squared_error(y_true, y_pred, squared=False)  # sklearn >= 0.22-ish
    except TypeError:
        return np.sqrt(mean_squared_error(y_true, y_pred))        # older sklearn

# --- Build X, y ---
need = ["Latitude", "Longitude", "Depth", "Mag"]
missing = [c for c in need if c not in df.columns]
if missing:
    raise KeyError(f"Missing columns {missing}. Available: {df.columns.tolist()}")

X = df[["Latitude", "Longitude", "Depth"]].copy()
X["Nst"] = df["Nst"].fillna(0) if "Nst" in df.columns else 0
X["Depth_log"] = np.log1p(np.clip(X["Depth"], a_min=0, a_max=None))

y = pd.to_numeric(df["Mag"], errors="coerce")
mask = y.notna()
X, y = X.loc[mask].reset_index(drop=True), y.loc[mask].reset_index(drop=True)

# --- Split (no leakage) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE
)

# --- Region clustering (fit on TRAIN only; keep integer labels) ---
km = KMeans(n_clusters=6, random_state=RANDOM_STATE, n_init=10).fit(
    X_train[["Latitude", "Longitude"]]
)
X_train = X_train.copy()
X_test  = X_test.copy()
X_train["Region"] = pd.Series(km.labels_, index=X_train.index)  # integers are fine
X_test["Region"]  = pd.Series(km.predict(X_test[["Latitude", "Longitude"]]),
                              index=X_test.index)

# --- Preprocessor (with sklearn version compatibility for OHE) ---
def _make_ohe():
    try:
        # sklearn >= 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        # older sklearn
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

num_cols = [c for c in ["Latitude", "Longitude", "Depth", "Nst", "Depth_log"] if c in X_train.columns]
cat_cols = ["Region"] if "Region" in X_train.columns else []

pre = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", _make_ohe(), cat_cols),
    ],
    remainder="drop",
)

# --- Polynomial interactions only (keeps feature count reasonable) ---
poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)

# --- Models ---
ridge = Pipeline([("pre", pre), ("poly", poly),
                  ("model", RidgeCV(alphas=np.logspace(-3, 3, 13), cv=5))])

lasso = Pipeline([("pre", pre), ("poly", poly),
                  ("model", LassoCV(alphas=np.logspace(-3, 1, 20), cv=5,
                                    max_iter=20000, random_state=RANDOM_STATE))])

enet  = Pipeline([("pre", pre), ("poly", poly),
                  ("model", ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8],
                                         alphas=np.logspace(-3, 1, 20),
                                         cv=5, max_iter=20000,
                                         random_state=RANDOM_STATE))])

huber = Pipeline([("pre", pre), ("poly", poly),
                  ("model", HuberRegressor())])

models = {
    "ElasticNetCV": enet,
    "LassoCV": lasso,
    "RidgeCV": ridge,
    "Huber": huber,
}

# --- Fit & evaluate ---
def evaluate(name, pipe):
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    return {
        "model": name,
        "R2": r2_score(y_test, y_pred),
        "RMSE": _rmse(y_test, y_pred),
        "pipe": pipe
    }

results = [evaluate(name, pipe) for name, pipe in models.items()]
results_df = (
    pd.DataFrame([{k: v for k, v in r.items() if k != "pipe"} for r in results])
      .sort_values("R2", ascending=False)
      .reset_index(drop=True)
)

print("Model comparisons (higher R², lower RMSE are better):")
display(results_df)

best = max(results, key=lambda r: r["R2"])
best_name, best_r2, best_rmse, best_pipe = best["model"], best["R2"], best["RMSE"], best["pipe"]
print(f"\nBest (linear family): {best_name} | R²={best_r2:.3f} | RMSE={best_rmse:.3f}")

# --- Quick sanity scatter plots (raw features vs target) ---
predictors = [c for c in ["Latitude", "Longitude", "Depth", "Nst"] if c in X_test.columns]
if len(predictors) > 0:
    fig, axes = plt.subplots(1, len(predictors), figsize=(4.2*len(predictors), 3.6), sharey=True)
    if len(predictors) == 1:
        axes = [axes]
    for ax, col in zip(axes, predictors):
        ax.scatter(X_test[col], y_test, s=10, alpha=0.6)
        ax.set_xlabel(col)
        ax.set_ylabel("Magnitude")
        ax.set_title(f"{col} vs Mag")
    plt.tight_layout()
    plt.show()

# --- Predict on new points (self-contained; works even after kernel restart) ---
try:
    best_pipe
except NameError:
    # Fallback if kernel restarted but results_df exists
    chosen_name = results_df.loc[0, "model"]
    best_pipe = models[chosen_name]
    best_pipe.fit(X_train, y_train)

try:
    km
except NameError:
    km = KMeans(n_clusters=6, random_state=RANDOM_STATE, n_init=10).fit(
        X_train[["Latitude", "Longitude"]]
    )

new_df = pd.DataFrame(
    [
        [23.42, 70.23, 16.0, 15],  # Bhuj (2001 Earthquake context)
        [32.10, 76.27, 10.0, 12],  # Kangra (Himalayan Belt)
        [28.70, 77.10, 25.0, 40]   # Delhi (NCR Region)
    ],
    columns=["Latitude", "Longitude", "Depth", "Nst"]
)
new_df["Depth_log"] = np.log1p(np.clip(new_df["Depth"], a_min=0, a_max=None))
new_df["Region"] = pd.Series(km.predict(new_df[["Latitude","Longitude"]]), index=new_df.index)  # keep ints

new_pred = best_pipe.predict(new_df)
print("New predictions (best linear):", new_pred)


# ============================================
# SVR (SVM Regression) — scaled + tuned
# ============================================
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

RANDOM_STATE = 42
WIDE_SEARCH = False  # set True to search wider (slower)

# --- Compatibility helper for RMSE on old/new sklearn ---
def _rmse(y_true, y_pred):
    """Return RMSE; works on both old and new sklearn."""
    try:
        return mean_squared_error(y_true, y_pred, squared=False)  # sklearn >= 0.22-ish
    except TypeError:
        return np.sqrt(mean_squared_error(y_true, y_pred))        # older sklearn

# --- 1) Build features/target (align with linear block) ---
need = ["Latitude", "Longitude", "Depth", "Mag"]
missing = [c for c in need if c not in df.columns]
if missing:
    raise KeyError(f"Missing columns {missing}. Available: {df.columns.tolist()}")

X = df[["Latitude", "Longitude", "Depth"]].copy()
X["Nst"] = df["Nst"].fillna(0) if "Nst" in df.columns else 0
X["Depth_log"] = np.log1p(np.clip(X["Depth"], a_min=0, a_max=None))

y = pd.to_numeric(df["Mag"], errors="coerce")
ok = y.notna()
X, y = X.loc[ok].reset_index(drop=True), y.loc[ok].reset_index(drop=True)

# --- 2) Train/test split (time-aware if timestamp exists & sorted) ---
use_time_split = "timestamp" in df.columns and df["timestamp"].is_monotonic_increasing
test_size = 0.2

if use_time_split:
    split_idx = int(len(X) * (1 - test_size))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    cv = TimeSeriesSplit(n_splits=3)
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE
    )
    cv = 3  # simple KFold(3)

# ===== 3) Baselines (context only) =====
# Dummy mean predictor
dummy = DummyRegressor(strategy="mean").fit(X_train, y_train)
y_dummy = dummy.predict(X_test)
print("[Dummy] R² = %.3f | RMSE = %.3f" % (r2_score(y_test, y_dummy), _rmse(y_test, y_dummy)))

# Reasonable tabular baseline
rf = RandomForestRegressor(
    n_estimators=300, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1
).fit(X_train, y_train)
y_rf = rf.predict(X_test)
print("[RF]    R² = %.3f | RMSE = %.3f" % (r2_score(y_test, y_rf), _rmse(y_test, y_rf)))

# ===== 4) SVR (scale → SVR) + GridSearch =====
svr_pipe = make_pipeline(StandardScaler(with_mean=True, with_std=True), SVR(kernel="rbf"))

if WIDE_SEARCH:
    Cs = np.logspace(-1, 3, 7)             # 0.1 .. 1000
    gammas = ["scale", "auto"] + list(np.logspace(-3, -1, 3))  # 0.001 .. 0.1
    eps = [0.05, 0.1, 0.2, 0.3]
else:
    Cs = [1, 10, 100]
    gammas = ["scale", "auto", 0.01]
    eps = [0.1, 0.2]

param_grid = {
    "svr__C": Cs,
    "svr__gamma": gammas,
    "svr__epsilon": eps,
}

grid = GridSearchCV(
    estimator=svr_pipe,
    param_grid=param_grid,
    scoring="r2",
    cv=cv,             # TimeSeriesSplit or KFold(3)
    n_jobs=-1,
    refit=True,
    verbose=0,
)
grid.fit(X_train, y_train)

best_svr = grid.best_estimator_
y_svr = best_svr.predict(X_test)

print("[SVR]   Best CV R² = %.3f | params = %s" % (grid.best_score_, grid.best_params_))
print("[SVR]   Test R² = %.3f | RMSE = %.3f" % (r2_score(y_test, y_svr), _rmse(y_test, y_svr)))

# ===== 5) (Optional) RF feature importances =====
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\n[RF] Feature importances:\n", importances.to_string())

# ===== 6) Predict on new points (DataFrame with same columns) =====
new_df = pd.DataFrame(
    [
        [23.42, 70.23, 16.0, 15],  # Bhuj
        [32.10, 76.27, 10.0, 12],  # Kangra
        [28.70, 77.10, 25.0, 40]   # Delhi
    ],
    columns=["Latitude", "Longitude", "Depth", "Nst"]
)
new_points["Depth_log"] = np.log1p(np.clip(new_points["Depth"], a_min=0, a_max=None))
new_pred_svr = best_svr.predict(new_points)
print("New SVR predictions:", new_pred_svr)


# ============================================
# SVR diagnostics & quick visuals
# ============================================
import numpy as np
import matplotlib.pyplot as plt

# --- 1) Parity plot: y_true vs y_pred ---
fig, ax = plt.subplots(figsize=(5.5, 4.5))
ax.scatter(y_test, y_svr, s=15, alpha=0.6)
lo = float(np.min([y_test.min(), y_svr.min()]))
hi = float(np.max([y_test.max(), y_svr.max()]))
ax.plot([lo, hi], [lo, hi], lw=1.5)  # y = x
ax.set_xlabel("Observed Magnitude")
ax.set_ylabel("Predicted Magnitude (SVR)")
ax.set_title("SVR Parity Plot")
plt.tight_layout()
plt.show()

# --- 2) Residuals vs fitted ---
res = y_test - y_svr
fig, ax = plt.subplots(figsize=(5.5, 4.5))
ax.scatter(y_svr, res, s=15, alpha=0.6)
ax.axhline(0, color="k", lw=1)
ax.set_xlabel("Fitted values (SVR)")
ax.set_ylabel("Residuals (y - ŷ)")
ax.set_title("SVR Residuals vs Fitted")
plt.tight_layout()
plt.show()

# --- 3) Residual histogram ---
fig, ax = plt.subplots(figsize=(5.5, 4.5))
ax.hist(res, bins=30)
ax.set_xlabel("Residual")
ax.set_ylabel("Count")
ax.set_title("SVR Residual Distribution")
plt.tight_layout()
plt.show()

# --- 4) Raw feature → target scatter (like your original) ---
predictors = [c for c in ["Latitude", "Longitude", "Depth", "Nst"] if c in X_test.columns]
if len(predictors) > 0:
    fig, axes = plt.subplots(1, len(predictors), figsize=(4.2*len(predictors), 3.6), sharey=True)
    if len(predictors) == 1:
        axes = [axes]
    for ax, col in zip(axes, predictors):
        ax.scatter(X_test[col], y_test, s=10, alpha=0.6)
        ax.set_xlabel(col)
        ax.set_ylabel("Magnitude")
        ax.set_title(f"{col} vs Mag")
    plt.tight_layout()
    plt.show()

# --- 5) RF feature importances (bar chart to match text output) ---
if hasattr(rf, "feature_importances_"):
    importances = np.array(rf.feature_importances_)
    feat_names = list(X.columns)
    order = np.argsort(importances)[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.bar(range(len(order)), importances[order])
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([feat_names[i] for i in order], rotation=45, ha="right")
    ax.set_ylabel("Importance")
    ax.set_title("Random Forest Feature Importances")
    plt.tight_layout()
    plt.show()


# ============================================
# Gaussian Naive Bayes on magnitude *categories*
# ============================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    confusion_matrix, classification_report
)

# --- 0) Use existing df if present; else load once ---
try:
    df
except NameError:
    df = pd.read_csv("query_india_EDA_ready.csv")

# --- 1) Required columns ---
need = ["Latitude", "Longitude", "Mag"]
miss = [c for c in need if c not in df.columns]
if miss:
    raise KeyError(f"Missing columns {miss}. Available: {df.columns.tolist()}")

# --- 2) Build target categories (bins) ---
bins   = [0, 5, 6, 7, np.inf]
labels = ["Minor", "Moderate", "Strong", "Major"]

d = df.dropna(subset=["Mag", "Latitude", "Longitude"]).copy()
d["MagCategory"] = pd.cut(
    d["Mag"], bins=bins, labels=labels, right=True, include_lowest=True
)

# If any class is empty after filtering, drop it to avoid stratify errors
value_counts = d["MagCategory"].value_counts().sort_index()
nonempty_labels = list(value_counts[value_counts > 0].index)
d = d[d["MagCategory"].isin(nonempty_labels)].copy()
d["MagCategory"] = d["MagCategory"].cat.remove_unused_categories()

# --- 3) Features ---
X = d[["Latitude", "Longitude"]].copy()
X["Nst"] = d["Nst"].fillna(0) if "Nst" in d.columns else 0
# Optional stabilizer; GNB assumes Gaussian per-feature—this is fine to include
# X["Depth"] = d["Depth"] if "Depth" in d.columns else 0

y = d["MagCategory"]  # categorical dtype

# --- 4) Split (stratified if >=2 classes) ---
if y.nunique() < 2:
    raise ValueError("Need at least 2 classes after binning to train a classifier.")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

# --- 5) Tune & train GNB (var_smoothing) ---
gnb = GaussianNB()
param_grid = {"var_smoothing": np.logspace(-12, -7, 6)}
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

grid = GridSearchCV(gnb, param_grid=param_grid, scoring="balanced_accuracy", cv=cv, n_jobs=-1)
grid.fit(X_train, y_train)

best_gnb = grid.best_estimator_
y_pred = best_gnb.predict(X_test)

# --- 6) Metrics ---
acc   = accuracy_score(y_test, y_pred)
bacc  = balanced_accuracy_score(y_test, y_pred)
f1    = f1_score(y_test, y_pred, average="macro")

print(f"[GNB] Best params: {grid.best_params_}")
print(f"[GNB] Test Accuracy = {acc:.3f} | Balanced Acc = {bacc:.3f} | Macro-F1 = {f1:.3f}")

# Confusion matrix using consistent label order
order = list(y.cat.categories)
cm = confusion_matrix(y_test, y_pred, labels=order)
print("\nConfusion matrix (rows=true, cols=pred):\n", pd.DataFrame(cm, index=order, columns=order))

print("\nClassification report:")
print(classification_report(y_test, y_pred, labels=order, target_names=order, zero_division=0))

# --- 7) Visuals ---
# (a) CM heatmap
fig, ax = plt.subplots(figsize=(5.5, 4.5))
im = ax.imshow(cm, cmap="Blues")
ax.set_xticks(range(len(order))); ax.set_xticklabels(order, rotation=45, ha="right")
ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title("GNB Confusion Matrix")
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.tight_layout(); plt.show()

# (b) Actual vs Predicted category scatter on map axes (lon/lat)
# encode categories → integers in the same order for color mapping
to_code = {lab: i for i, lab in enumerate(order)}
y_true_codes = y_test.map(to_code)
y_pred_codes = pd.Series(y_pred, index=y_test.index).map(to_code)

fig, axs = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
axs[0].scatter(X_test["Longitude"], X_test["Latitude"], c=y_true_codes, s=12)
axs[0].set_title("Actual Category"); axs[0].set_xlabel("Longitude"); axs[0].set_ylabel("Latitude")

axs[1].scatter(X_test["Longitude"], X_test["Latitude"], c=y_pred_codes, s=12)
axs[1].set_title("Predicted Category"); axs[1].set_xlabel("Longitude")

plt.tight_layout(); plt.show()

# --- 8) Predict on new points (match columns) ---
new_df = pd.DataFrame(
    [
        [23.42, 70.23, 15],  # Bhuj (Lat, Long, Nst)
        [32.10, 76.27, 12],  # Kangra
        [28.70, 77.10, 40]   # Delhi
    ],
    columns=["Latitude", "Longitude", "Nst"]  # <--- EXACTLY matching training columns
)

# Use 'new_df', not 'new_points'
new_pred = best_gnb.predict(new_df)
print("New GNB predictions:", new_pred)


# ============================================
# Random Forest Regressor — clean, tuned, plotted
# ============================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import randint

# --- 0) Use existing df if present; else load once ---
try:
    df
except NameError:
    df = pd.read_csv("query_india_EDA_ready.csv")

RANDOM_STATE = 42
DO_TUNING   = True   # set False to skip RandomizedSearch (faster)

# --- 1) Features / target (consistent with other blocks) ---
need = ["Latitude", "Longitude", "Depth", "Mag"]
missing = [c for c in need if c not in df.columns]
if missing:
    raise KeyError(f"Missing columns: {missing}")

X = df[["Latitude", "Longitude", "Depth"]].copy()
X["Nst"] = df["Nst"].fillna(0) if "Nst" in df.columns else 0
X["Depth_log"] = np.log1p(np.clip(X["Depth"], a_min=0, a_max=None))

y = pd.to_numeric(df["Mag"], errors="coerce")
mask = y.notna()
X, y = X.loc[mask].reset_index(drop=True), y.loc[mask].reset_index(drop=True)

# --- 2) Split (time-aware if timestamp exists & is sorted) ---
use_time_split = "timestamp" in df.columns and df["timestamp"].is_monotonic_increasing
test_size = 0.3

if use_time_split:
    split_idx = int(len(X) * (1 - test_size))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    cv = TimeSeriesSplit(n_splits=3)
else:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE
    )
    cv = 3

# --- 3) Base model (good defaults) ---
rf_base = RandomForestRegressor(
    n_estimators=300,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    random_state=RANDOM_STATE,
    n_jobs=-1,
    oob_score=False
)
rf_base.fit(X_train, y_train)

# --- 4) Optional tuning (quick RandomizedSearch) ---
if DO_TUNING:
    param_dist = {
        "n_estimators": randint(300, 800),
        "max_depth": randint(6, 30),
        "min_samples_split": randint(2, 10),
        "min_samples_leaf": randint(1, 6),
        "max_features": ["sqrt", 0.7, 0.9, 1.0],
        "bootstrap": [True],
    }
    rsearch = RandomizedSearchCV(
        estimator=RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        param_distributions=param_dist,
        n_iter=25,
        scoring="r2",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=0,
        refit=True,
    )
    rsearch.fit(X_train, y_train)
    rf_best = rsearch.best_estimator_
    best_params = rsearch.best_params_
else:
    rf_best = rf_base
    best_params = rf_base.get_params()

# --- 5) Evaluate ---
y_pred = rf_best.predict(X_test)
r2   = r2_score(y_test, y_pred)
# FIXED: Just use numpy directly, no need for helper functions
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"[RF] Test R² = {r2:.3f} | RMSE = {rmse:.3f}")
print(f"[RF] Params: {best_params}")

# --- 6) Visualizations (matplotlib only) ---
# (a) Feature importance (sorted)
imp = pd.Series(rf_best.feature_importances_, index=X.columns).sort_values(ascending=True)
plt.figure(figsize=(6, 4.5))
plt.barh(imp.index, imp.values)
plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()

# (b) Residuals vs Predicted
res = y_test - y_pred
plt.figure(figsize=(6, 4.5))
plt.scatter(y_pred, res, s=15, alpha=0.6)
plt.axhline(0, color="k", lw=1)
plt.xlabel("Predicted Magnitude")
plt.ylabel("Residual (Actual - Predicted)")
plt.title("Residuals vs Predicted (RF)")
plt.tight_layout()
plt.show()

# (c) Parity plot (Actual   vs Predicted)
low, high = float(min(y_test.min(), y_pred.min())), float(max(y_test.max(), y_pred.max()))
plt.figure(figsize=(6, 4.5))
plt.scatter(y_test, y_pred, s=15, alpha=0.6)
plt.plot([low, high], [low, high], "r--", lw=1)
plt.xlabel("Actual Magnitude")
plt.ylabel("Predicted Magnitude")
plt.title("Actual vs Predicted (RF)")
plt.tight_layout()
plt.show()

# --- 7) Predict on new points (same feature schema) ---
new_df = pd.DataFrame(
    [
        [23.42, 70.23, 16.0, 15],  # Bhuj
        [32.10, 76.27, 10.0, 12],  # Kangra
        [28.70, 77.10, 25.0, 40]   # Delhi
    ],
    columns=["Latitude", "Longitude", "Depth", "Nst"]
)

# FIXED: Use 'new_df' consistently (was 'new_points' before)
new_df["Depth_log"] = np.log1p(np.clip(new_df["Depth"], a_min=0, a_max=None))
new_pred_rf = rf_best.predict(new_df)
print("New RF predictions:", new_pred_rf)

# =============================================================================
# MASTER SCRIPT: SEISMIC HOTSPOTS & MAJOR EARTHQUAKE SCENARIO (2026-2036)
# =============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import geopandas as gpd
import random
import warnings
from pathlib import Path

# Suppress annoying warnings for the report
warnings.filterwarnings("ignore")
RANDOM_STATE = 42

# =============================================================================
# 1. CORE FUNCTIONS (Grid, Simulation, Projection)
# =============================================================================

def build_hotspot_grid(df, lat_col="Latitude", lon_col="Longitude", mag_col="Mag", ts_col="timestamp", cell_size=0.5, min_mag_for_rate=4.5):
    """Builds the historical seismic density grid."""
    cols_needed = [lat_col, lon_col, mag_col, ts_col]
    d = df[cols_needed].dropna().copy()
    d[ts_col] = pd.to_datetime(d[ts_col])
    d["year"] = d[ts_col].dt.year
    n_years = d["year"].nunique()

    d["lat_bin"] = np.floor(d[lat_col] / cell_size) * cell_size
    d["lon_bin"] = np.floor(d[lon_col] / cell_size) * cell_size

    grp = d.groupby(["lat_bin", "lon_bin"])
    stats = grp.agg(
        count_all=(mag_col, "size"),
        count_mthr=(mag_col, lambda x: (x >= min_mag_for_rate).sum()),
        avg_mag=(mag_col, "mean"),
        max_mag=(mag_col, "max")
    ).reset_index()

    stats["cell_lat_center"] = stats["lat_bin"] + cell_size / 2.0
    stats["cell_lon_center"] = stats["lon_bin"] + cell_size / 2.0
    stats["annual_rate_mthr"] = stats["count_mthr"] / n_years

    # Risk Index = Frequency * log(Magnitude)
    stats["risk_index"] = stats["annual_rate_mthr"] * np.log1p(stats["avg_mag"].clip(lower=0))
    return stats[stats["count_all"] > 0].reset_index(drop=True)

def build_simulation_bricks(df, grid_df, lat_col="Latitude", lon_col="Longitude", mag_col="Mag", ts_col="timestamp", min_mag_for_rate=4.5, cell_size=0.5):
    """Prepares probability weights and magnitude pools for Monte Carlo simulation."""
    d = df.dropna(subset=[lat_col, lon_col, mag_col, ts_col]).copy()
    d[ts_col] = pd.to_datetime(d[ts_col])
    d = d[d[mag_col] >= min_mag_for_rate]

    n_years = d[ts_col].dt.year.nunique()
    total_rate_per_year = len(d) / n_years

    d["lat_bin"] = np.floor(d[lat_col] / cell_size) * cell_size
    d["lon_bin"] = np.floor(d[lon_col] / cell_size) * cell_size

    cell_mags = {}
    for (lat_bin, lon_bin), grp in d.groupby(["lat_bin", "lon_bin"]):
        cell_mags[(lat_bin, lon_bin)] = grp[mag_col].values

    weights = grid_df["annual_rate_mthr"].values.copy()
    weights = np.maximum(weights, 0)
    probs = weights / weights.sum()

    return {
        "cell_coords": grid_df[["lat_bin", "lon_bin"]].to_numpy(),
        "cell_probs": probs,
        "cell_mags": cell_mags,
        "global_mags": d[mag_col].values,
        "total_rate_per_year": total_rate_per_year,
        "cell_size": cell_size,
    }

def simulate_events_for_year(year, sim_bricks, random_state=None, depth_series=None, scenario_id=1):
    """Monte Carlo step: Simulates earthquakes for a single year."""
    rng = np.random.default_rng(random_state)
    n_events = rng.poisson(sim_bricks["total_rate_per_year"])

    if n_events == 0: return pd.DataFrame()

    cell_idx = rng.choice(len(sim_bricks["cell_coords"]), size=n_events, p=sim_bricks["cell_probs"])
    rows = []

    for idx in cell_idx:
        lat_bin, lon_bin = sim_bricks["cell_coords"][idx]
        lat = float(lat_bin + rng.uniform(0, sim_bricks["cell_size"]))
        lon = float(lon_bin + rng.uniform(0, sim_bricks["cell_size"]))

        key = (lat_bin, lon_bin)
        mags = sim_bricks["cell_mags"].get(key, sim_bricks["global_mags"])
        mag = float(rng.choice(mags))
        depth = float(rng.choice(depth_series.values)) if depth_series is not None else np.nan

        rows.append({
            "year": int(year), "Latitude": lat, "Longitude": lon,
            "Mag": mag, "Depth": depth, "scenario_id": int(scenario_id)
        })
    return pd.DataFrame(rows)

def simulate_horizon(start_year, end_year, sim_bricks, random_state=None, depth_series=None):
    """Simulates the full time horizon."""
    rng = np.random.default_rng(random_state)
    all_years = []
    for year in range(start_year, end_year + 1):
        df_y = simulate_events_for_year(year, sim_bricks, random_state=rng.integers(0, 1e6), depth_series=depth_series)
        all_years.append(df_y)
    return pd.concat(all_years, ignore_index=True) if all_years else pd.DataFrame()

# =============================================================================
# 2. SCENARIO INJECTION (The "Stress Test")
# =============================================================================

def inject_extreme_scenario(sim_df, num_events=1, mag_min=8.0, mag_max=8.6, random_state=None, target_years=None):
    """
    Injects a 'Great Earthquake' scenario in the  Seismic Gap.
    """
    if target_years is None: target_years = [2030, 2031, 2032, 2033, 2034, 2035]

    # Coordinates: Seismic Gap in Main Himalayan Thrust)
    lat_min, lat_max = 27.5, 29.0
    lon_min, lon_max = 83.0, 86.0

    rng = np.random.default_rng(random_state)

    scenario_df = pd.DataFrame({
        "year": [random.choice(target_years) for _ in range(num_events)],
        "Latitude": rng.uniform(lat_min, lat_max, num_events),
        "Longitude": rng.uniform(lon_min, lon_max, num_events),
        "Mag": rng.uniform(mag_min, mag_max, num_events),
        "Depth": 15.0, # Shallow thrust fault
        "scenario_id": [999] * num_events # ID 999 = Scenario Event
    })

    print(f">> Scenario Injected: {num_events} Major Event(s) (Mw {mag_min}-{mag_max}) in Nepal Gap.")
    return pd.concat([sim_df, scenario_df], ignore_index=True)

# =============================================================================
# 3. GEOPANDAS HELPERS & PLOTTING (FIXED)
# =============================================================================

def make_india_boundary():
    """Robustly loads India boundary (tries geodatasets first, falls back to download)."""
    try:
        from geodatasets import get_path
        world = gpd.read_file(get_path("naturalearth.admin_0_countries"))
        return world[world["ADMIN"] == "India"].to_crs("EPSG:4326")
    except:
        # Fallback to local cache if geodatasets isn't available
        url = "https://naturalearth.s3.amazonaws.com/110m_cultural/ne_110m_admin_0_countries.zip"
        cache = Path("ne_cache")
        cache.mkdir(exist_ok=True)
        zip_path = cache / "ne_110m_admin_0_countries.zip"
        if not zip_path.exists():
            import urllib.request
            urllib.request.urlretrieve(url, zip_path)
        world = gpd.read_file(f"zip://{zip_path}")
        return world[world["ADMIN"] == "India"].to_crs("EPSG:4326")

def plot_simulated_map(sim_df, year, gdf_boundary):
    """Plots the simulated events for a specific year on the map."""
    d = sim_df[sim_df["year"] == year]
    if d.empty: return

    fig, ax = plt.subplots(figsize=(8, 8))
    gdf_boundary.plot(ax=ax, color='white', edgecolor='black', linewidth=0.8)

    # Identify scenario events (ID 999)
    is_scenario = d["scenario_id"] == 999

    # 1. Background Seismicity (Standard Events)
    d_background = d[~is_scenario]
    if not d_background.empty:
        sc = ax.scatter(
            d_background["Longitude"],
            d_background["Latitude"],
            c=d_background["Mag"],
            cmap="viridis",
            s=20 + 10*(d_background["Mag"]-4),
            alpha=0.7,
            label="Background Seismicity"
        )
        plt.colorbar(sc, label="Magnitude")

    # 2. Scenario Events (The "Big One" - Now a Circle)
    if is_scenario.any():
        d_scenario = d[is_scenario]
        ax.scatter(
            d_scenario["Longitude"],
            d_scenario["Latitude"],
            c='red',
            marker='o',      # <--- CHANGED FROM '*' TO 'o' (Circle)
            s=300,           # Still big, so you don't miss it
            edgecolor='black',
            label="Scenario Event"
        )

    plt.title(f"Projected Seismicity: Year {year}")
    plt.legend(loc='lower left')
    plt.show()

# =============================================================================
# 4. MAIN EXECUTION FLOW
# =============================================================================

# A. Load Data
try:
    df = pd.read_csv("query_india_EDA_ready.csv")
    # Quick dirty timestamp fix
    df["timestamp"] = pd.to_datetime(df["Date(YYYY/MM/DD)"] + " " + df["Time"], errors='coerce', format='mixed')
    df = df.dropna(subset=["timestamp", "Latitude", "Longitude", "Mag"])
except Exception as e:
    print(f"Data Load Error: {e}. Make sure 'query_india_EDA_ready.csv' is in the folder.")
    df = pd.DataFrame() # Stop execution gracefully

if not df.empty:
    # B. Build Historical Grid
    grid_df = build_hotspot_grid(df, cell_size=0.5, min_mag_for_rate=4.5)

    # C. Run Simulation (2026 - 2036)
    sim_bricks = build_simulation_bricks(df, grid_df, min_mag_for_rate=4.5)
    sim_df = simulate_horizon(2026, 2036, sim_bricks, random_state=RANDOM_STATE, depth_series=df["Depth"])

    # D. Inject Scenario
    sim_df_final = inject_extreme_scenario(sim_df, num_events=1, mag_min=8.2, mag_max=8.4, target_years=[2032, 2033])

    # E. Plotting
    india_gdf = make_india_boundary()

    # Find which year got the big one and plot it
    scenario_year = sim_df_final[sim_df_final["scenario_id"] == 999]["year"].iloc[0]
    print(f"Visualizing Scenario Year: {scenario_year}")
    plot_simulated_map(sim_df_final, scenario_year, india_gdf)

# ==========================================
# PLOT 1: HISTORICAL SEISMIC HEATMAP
# ==========================================
def plot_historical_heatmap(grid_df, gdf_boundary):
    """
    Plots the historical seismic risk grid (The 'Heatmap').
    Redder dots = Higher Risk (Frequency * Magnitude).
    Larger dots = Higher Frequency.
    """
    if grid_df.empty:
        print("Grid is empty. Cannot plot.")
        return

    # Create a GeoDataFrame for the grid centers
    geometry = gpd.points_from_xy(grid_df["cell_lon_center"], grid_df["cell_lat_center"])
    gdf_grid = gpd.GeoDataFrame(grid_df, geometry=geometry, crs="EPSG:4326")

    fig, ax = plt.subplots(figsize=(10, 10)) # Big square plot

    # 1. Base Map (India Boundary)
    gdf_boundary.plot(ax=ax, color='#f0f0f0', edgecolor='black', linewidth=0.8, zorder=1)

    # 2. Risk Scatter
    sc = ax.scatter(
        gdf_grid["cell_lon_center"],
        gdf_grid["cell_lat_center"],
        c=gdf_grid["risk_index"],
        s=gdf_grid["annual_rate_mthr"] * 800 + 10, # Exaggerate size for visibility
        cmap="Reds",
        alpha=0.7,
        edgecolors="none",
        zorder=2,
        label="High Risk Zones"
    )

    plt.colorbar(sc, label="Seismic Risk Index (Freq × Log(Mag))", fraction=0.03, pad=0.04)
    plt.title("Historical Seismic Density & Risk (1900-2023)")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.show()

# EXECUTE
plot_historical_heatmap(grid_df, india_gdf)

# ==========================================
# PLOT 2: STOCHASTIC TIMELINE (2026-2036)
# ==========================================
def plot_projection_timeline(df, start_year=2026, end_year=2036, random_state=42):
    """
    Calculates annual earthquake counts and projects them forward using Poisson sampling.
    """
    # 1. Calculate Historical Stats
    d = df.dropna(subset=["timestamp", "Mag"]).copy()
    d["year"] = d["timestamp"].dt.year
    d = d[d["Mag"] >= 4.5] # Only count significant quakes

    avg_count = d.groupby("year").size().mean()
    print(f"Historical Average (Mag >= 4.5): {avg_count:.2f} earthquakes/year")

    # 2. Generate Future Projection (Poisson Process)
    rng = np.random.default_rng(random_state)
    years = np.arange(start_year, end_year + 1)
    projected_counts = rng.poisson(avg_count, size=len(years))

    # 3. Plot
    plt.figure(figsize=(10, 5))

    # Plot the line
    plt.plot(years, projected_counts, marker='o', linestyle='-', color='teal', linewidth=2, label="Projected Frequency")

    # Plot the historical average baseline
    plt.axhline(avg_count, color='red', linestyle='--', alpha=0.6, label="Historical Average")

    plt.title(f"Projected Annual Earthquake Frequency (Scenario 2026-2036)")
    plt.xlabel("Year")
    plt.ylabel("Number of Earthquakes (Mag >= 4.5)")
    plt.xticks(years)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

# EXECUTE
plot_projection_timeline(df)

# ==========================================
# PLOT 3: INTERACTIVE SCENARIO MAP
# ==========================================
import folium

def display_interactive_scenario(sim_df, year):
    """
    Generates and DISPLAYS an interactive Leaflet map in the notebook.
    """
    d = sim_df[sim_df["year"] == year].copy()
    if d.empty:
        print(f"No events found for year {year}")
        return None

    # Center map on India (approximate center)
    m = folium.Map(location=[22.0, 78.0], zoom_start=5, tiles="CartoDB positron")

    # 1. Add Scenario Events (Red Stars)
    scenario_events = d[d["scenario_id"] == 999]
    for _, row in scenario_events.iterrows():
        folium.Marker(
            location=[row["Latitude"], row["Longitude"]],
            popup=f"<b>SCENARIO EVENT (NEPAL)</b><br>Mag: {row['Mag']:.2f}<br>Depth: {row['Depth']}km",
            icon=folium.Icon(color="red", icon="star", prefix="fa")
        ).add_to(m)

    # 2. Add Background Events (Circles)
    background_events = d[d["scenario_id"] != 999]
    for _, row in background_events.iterrows():
        # Color logic: Blue = Minor, Orange = Moderate, Red = Major
        if row["Mag"] < 5.0:
            color = "#3186cc" # Blue
        elif row["Mag"] < 6.0:
            color = "#ff7800" # Orange
        else:
            color = "crimson" # Red

        radius = (row["Mag"] - 3.5) * 3  # Scale size

        folium.CircleMarker(
            location=[row["Latitude"], row["Longitude"]],
            radius=max(2, radius),
            color=color,
            fill=True,
            fill_opacity=0.6,
            popup=f"Mag: {row['Mag']:.2f}"
        ).add_to(m)

    return m

# EXECUTE (Dynamically finds the scenario year)
try:
    # Find the year where we injected the scenario
    scen_year = sim_df_final[sim_df_final["scenario_id"] == 999]["year"].iloc[0]
    print(f"Rendering Interactive Map for Scenario Year: {scen_year}...")

    # This variable must be the LAST line in the cell to display
    interactive_map = display_interactive_scenario(sim_df_final, scen_year)
    display(interactive_map)
except IndexError:
    print("No scenario events found to plot.")
except NameError:
    print("Error: sim_df_final is not defined. Run the Master Script first.")

# ==========================================
# TIMELINE VISUALIZATION (2030-2035)
# ==========================================

print("Generating seismic projection maps for 2030-2035...")

# Ensure we use the updated plotting function
for year in range(2030, 2036):
    # Check if this year has data before plotting to avoid empty plot errors
    if not sim_df_final[sim_df_final["year"] == year].empty:
        print(f"--- Map for Year {year} ---")
        plot_simulated_map(sim_df_final, year, india_gdf)
    else:
        print(f"Year {year}: No significant seismic events simulated.")