"""Shared helpers for the S355 / AM fatigue crack growth XGBoost model.

Every notebook section imports from here, so cleaning, features and model
code live in one place.
"""
import json
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupShuffleSplit

# Column names as they appear in the datasheets
DK = "ΔK (Nmm^(3/2))"
DADN = "da/dN (mm/cycle)"
RATIO = "R Ratio"
YIELD = "Yield Strength (MPa)"

# Model inputs. Order matters: models are fitted and applied by position.
FEATS = ["log_dK", "R_ratio", "is_HAZ", "log_yield"]
# Optional extra inputs. Missing values are allowed; XGBoost routes them separately.
FEATS_EXT = FEATS + ["log_E", "log_UTS"]
FEATS_KMAX = FEATS + ["log_kmax"]

# Default setting. The tuning step in the notebook replaces it.
PARAMS = {"objective": "reg:squarederror", "eta": 0.1, "max_depth": 3,
          "min_child_weight": 5, "subsample": 0.8, "colsample_bytree": 0.8}
ROUNDS = 1000
EARLY_STOP = 30

DK_MIN_MPA = 3.0                       # below this, growth is near threshold
EXCLUDED_STAGES = {"stage i - near threshold", "stage iii", "invalid data"}
UNIT_CHECK_FRACTION = 0.5              # above this share out of range, units are probably wrong


def _norm(series):
    """Lowercase, stripped text, so 'Air', 'air' and ' air ' all match."""
    return series.astype(str).str.strip().str.lower()


def load_source(path, alloy_col, prefix, temperature=None, log=print):
    """Read a datasheet and return rows in the model's layout.

    alloy_col=None labels every row with the source name (use for the
    single-steel original datasheet). Every removal is logged with its count.
    """
    raw = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    log(f"{path}: {len(raw)} rows, {raw['Test ID'].nunique()} tests")
    d = raw[_norm(raw["Environment"]) == "air"]
    log(f"  air only: {len(d)} rows")
    if temperature is not None and "Temperature" in d.columns:
        d = d[pd.to_numeric(d["Temperature"], errors="coerce") == temperature]
        log(f"  {temperature} °C only: {len(d)} rows")
    d = d[_norm(d["Material Type"]).isin(["bm", "haz"])]
    log(f"  base metal or HAZ only: {len(d)} rows")
    d = d[~_norm(d["Stage Label"]).isin(EXCLUDED_STAGES)]
    log(f"  excluding threshold, Stage III and invalid: {len(d)} rows")

    for c in [DK, DADN, RATIO, YIELD]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    n = len(d)
    d = d.dropna(subset=[DK, DADN, RATIO, YIELD])
    log(f"  missing ΔK, da/dN, R or yield removed: {n - len(d)}")
    n = len(d)
    d = d[(d[DK] > 0) & (d[DADN] > 0) & (d[YIELD] > 0)]
    log(f"  non-positive values removed: {n - len(d)}")

    dK = d[DK].values / np.sqrt(1000)            # N·mm^(-3/2) -> MPa√m
    dadn = d[DADN].values                         # mm/cycle
    bad_units = (dK < 0.1) | (dK > 500) | (dadn < 1e-12) | (dadn > 1e-2)
    if bad_units.mean() > UNIT_CHECK_FRACTION:
        raise ValueError(f"{path}: most values are outside plausible ranges; check the units")
    if bad_units.any():
        log(f"  outside plausible unit ranges, removed: {bad_units.sum()}")
    keep = ~bad_units
    d, dK, dadn = d[keep], dK[keep], dadn[keep]

    near = dK < DK_MIN_MPA
    log(f"  ΔK below {DK_MIN_MPA} MPa√m removed: {near.sum()}")
    d, dK, dadn = d[~near], dK[~near], dadn[~near]

    out = pd.DataFrame({
        "Test ID": prefix + d["Test ID"].astype(str).values,
        "Alloy": (d[alloy_col].astype(str).str.strip().values if alloy_col
                  else np.repeat(prefix.rstrip("-"), len(d))),
        "DOI": (d["DOI"].fillna("").astype(str).str.strip().str.lower().values
                if "DOI" in d.columns else np.repeat("", len(d))),
        "dK_MPa": dK,
        "log_dK": np.log10(dK),
        "R_ratio": d[RATIO].values,
        "is_HAZ": (_norm(d["Material Type"]) == "haz").astype(float).values,
        "log_yield": np.log10(d[YIELD].values),
        "log_dadN": np.log10(dadn),
        "log_kmax": np.log10(dK / (1 - d[RATIO].values)),   # K_max = ΔK/(1−R)
    })
    log(f"  kept: {len(out)} rows, {out['Test ID'].nunique()} tests")
    return out.reset_index(drop=True)


def drop_overlap(frame, reference, log=print):
    """Remove tests in `frame` that match a test in `reference` on both DOI and alloy.

    Matching on DOI alone would also drop other alloys from the same paper.
    The removed pairs are printed so you can check them.
    """
    ref_keys = set(zip(reference["DOI"], reference["Alloy"])) - {("", ""), ("nan", "nan")}
    hit = pd.Series([k in ref_keys for k in zip(frame["DOI"], frame["Alloy"])], index=frame.index)
    if hit.any():
        log("  duplicate tests removed (DOI and alloy match the reference):")
        for doi, alloy in sorted(set(zip(frame.loc[hit, "DOI"], frame.loc[hit, "Alloy"]))):
            n = frame.loc[hit & (frame["DOI"] == doi) & (frame["Alloy"] == alloy), "Test ID"].nunique()
            log(f"    {alloy}  {doi}  ({n} tests)")
    log(f"  overlap removed: {frame.loc[hit, 'Test ID'].nunique()} tests, {hit.sum()} rows")
    return frame[~hit].copy()


def add_properties(frame, path="material_properties.csv", log=print):
    """Join Young's modulus and UTS by Test ID. Adds log_E and log_UTS (NaN where missing)."""
    props = pd.read_csv(path)
    props["Test ID"] = props["Test ID"].astype(str)
    out = frame.merge(props, on="Test ID", how="left")
    out["log_E"] = np.log10(out["E_GPa"].astype(float))
    out["log_UTS"] = np.log10(out["UTS_MPa"].astype(float))
    source = out["Test ID"].str.split("-").str[0]
    for src, g in out.groupby(source):
        t = g.groupby("Test ID")[["E_GPa", "UTS_MPa"]].apply(lambda x: x.notna().any())
        log(f"  {src}: {len(t)} tests; modulus for {int(t['E_GPa'].sum())} tests "
            f"({g['E_GPa'].notna().mean():.0%} of rows), UTS for {int(t['UTS_MPa'].sum())} tests "
            f"({g['UTS_MPa'].notna().mean():.0%} of rows)")
    return out.drop(columns=["E_GPa", "UTS_MPa"])


# ----- test-level model -----
# One Paris line per test. Two XGBoost models predict the line from test-level inputs:
# the log rate at a reference ΔK (10 MPa√m), and the slope. Each test counts once.
TT_FEATS = ["R_ratio", "is_HAZ", "log_yield"]
REF_LOG_DK = float(np.log10(10.0))
PARAMS_TT = {"objective": "reg:squarederror", "eta": 0.05, "max_depth": 2,
             "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 1.0}
MIN_POINTS = 5
MIN_SPAN = 0.3                         # decades of ΔK a test must cover to give a stable slope
SLOPE_BOUNDS = (1.5, 6.0)              # physical screen applied to training tests only


def test_table(frame, min_points=MIN_POINTS):
    """One row per test: its Paris line, plus the test-level inputs."""
    rows = []
    for tid, g in frame.groupby("Test ID"):
        if len(g) < min_points or g["log_dK"].nunique() < 2:
            continue
        slope, intercept = np.polyfit(g["log_dK"], g["log_dadN"], 1)
        rows.append({"Test ID": tid, "Alloy": g["Alloy"].iloc[0], "n": len(g),
                     "span": float(g["log_dK"].max() - g["log_dK"].min()),
                     "R_ratio": float(g["R_ratio"].median()),
                     "is_HAZ": float(g["is_HAZ"].iloc[0]),
                     "log_yield": float(g["log_yield"].iloc[0]),
                     "slope": float(slope),
                     "log_rate_ref": float(slope * REF_LOG_DK + intercept)})
    return pd.DataFrame(rows)


def clean_test_table(tt, log=print):
    """Training screen: enough ΔK span and a slope inside the physical bounds."""
    lo, hi = SLOPE_BOUNDS
    keep = (tt["span"] >= MIN_SPAN) & tt["slope"].between(lo, hi)
    log(f"  training tests kept: {int(keep.sum())} of {len(tt)} "
        f"(span < {MIN_SPAN} or slope outside {lo}–{hi} removed)")
    return tt[keep]


def split_tests(tt, seed=42, val_frac=0.15):
    """Random split of tests (each test is one row here)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(tt))
    n_val = max(1, int(round(len(tt) * val_frac)))
    return tt.iloc[idx[n_val:]], tt.iloc[idx[:n_val]]


def _tt_predict(models, feats):
    ref = models["log_rate_ref"].predict(xgb.DMatrix(feats[TT_FEATS]),
                                         iteration_range=(0, models["log_rate_ref"].best_iteration + 1))
    slope = models["slope"].predict(xgb.DMatrix(feats[TT_FEATS]),
                                    iteration_range=(0, models["slope"].best_iteration + 1))
    return ref, slope


def fit_test_model(tt_train, tt_val, seed=42, params=None, rounds=ROUNDS):
    p = dict(PARAMS_TT if params is None else params, seed=seed)
    models = {}
    for target in ["log_rate_ref", "slope"]:
        models[target] = xgb.train(
            p, xgb.DMatrix(tt_train[TT_FEATS], label=tt_train[target]), rounds,
            evals=[(xgb.DMatrix(tt_val[TT_FEATS], label=tt_val[target]), "val")],
            early_stopping_rounds=EARLY_STOP, verbose_eval=False)
    return models


def predict_test_model(models, tt_feat, rows):
    """Row predictions. tt_feat gives each test's inputs; rows give the ΔK values."""
    ref, slope = _tt_predict(models, tt_feat)
    lookup = pd.DataFrame({"Test ID": tt_feat["Test ID"].values, "ref": ref, "slope": slope})
    r = rows[["Test ID", "log_dK"]].merge(lookup, on="Test ID", how="left")
    return (r["ref"] + r["slope"] * (r["log_dK"] - REF_LOG_DK)).values


def predict_new_test_model(models, dK_MPa, R_ratio, yield_MPa, is_HAZ=0.0):
    """da/dN in mm/cycle for new points. Each point is treated as its own test."""
    dK = np.atleast_1d(np.asarray(dK_MPa, float))
    feats = pd.DataFrame({
        "R_ratio": np.broadcast_to(np.asarray(R_ratio, float), dK.shape),
        "is_HAZ": np.broadcast_to(np.asarray(is_HAZ, float), dK.shape),
        "log_yield": np.log10(np.broadcast_to(np.asarray(yield_MPa, float), dK.shape)),
    })
    ref, slope = _tt_predict(models, feats)
    return 10 ** (ref + slope * (np.log10(dK) - REF_LOG_DK))


def loao_test_level(pool, params=None, seed=42, min_tests=5):
    """Leave-one-alloy-out for the test-level model. Scores rows of tests with >= MIN_POINTS points."""
    tt_all = test_table(pool)
    counts = tt_all.groupby("Alloy")["Test ID"].nunique()
    rows = []
    for alloy in counts[counts >= min_tests].index:
        tt_rest = clean_test_table(tt_all[tt_all["Alloy"] != alloy], log=lambda *a: None)
        tr, va = split_tests(tt_rest, seed)
        models = fit_test_model(tr, va, seed, params)
        held_tt = tt_all[tt_all["Alloy"] == alloy]
        held_rows = pool[pool["Test ID"].isin(held_tt["Test ID"])]
        pred = predict_test_model(models, held_tt, held_rows)
        rows.append({"held_out": alloy, "tests": len(held_tt), "rows": len(held_rows),
                     "rmse": rmse(held_rows["log_dadN"], pred)})
    return pd.DataFrame(rows)


def training_ranges(frame):
    return {"dK_MPa": [float(frame["dK_MPa"].min()), float(frame["dK_MPa"].max())],
            "R_ratio": [float(frame["R_ratio"].min()), float(frame["R_ratio"].max())],
            "yield_MPa": [float(10 ** frame["log_yield"].min()), float(10 ** frame["log_yield"].max())]}


# ----- fitting and evaluation -----

def split_train_val(frame, seed=42):
    """Split by test, so no test appears in both sets."""
    tr, va = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
                  .split(frame, groups=frame["Test ID"]))
    return frame.iloc[tr], frame.iloc[va]


def test_weights(frame):
    """Weight each row by 1/(points in its test), normalised to mean 1."""
    n = frame.groupby("Test ID")["Test ID"].transform("size").astype(float)
    w = 1.0 / n
    return (w / w.mean()).values


def fit_xgb(train, val, seed=42, params=None, rounds=ROUNDS, feats=FEATS, weighted=False):
    """Train an XGBoost regressor on log10(da/dN), stopping early on the validation tests."""
    p = dict(PARAMS if params is None else params, seed=seed)
    w_tr = test_weights(train) if weighted else None
    w_va = test_weights(val) if weighted else None
    return xgb.train(p, xgb.DMatrix(train[feats], label=train["log_dadN"], weight=w_tr), rounds,
                     evals=[(xgb.DMatrix(val[feats], label=val["log_dadN"], weight=w_va), "val")],
                     early_stopping_rounds=EARLY_STOP, verbose_eval=False)


def predict_xgb(b, frame, feats=FEATS):
    return b.predict(xgb.DMatrix(frame[feats]), iteration_range=(0, b.best_iteration + 1))


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def loao_scores(pool, params=None, seed=42, min_tests=5, feats=FEATS, weighted=False):
    """Leave-one-alloy-out RMSE, one row per held-out alloy with at least `min_tests` tests."""
    counts = pool.groupby("Alloy")["Test ID"].nunique()
    rows = []
    for alloy in counts[counts >= min_tests].index:
        test = pool[pool["Alloy"] == alloy]
        rest = pool[pool["Alloy"] != alloy]
        train, val = split_train_val(rest, seed)
        b = fit_xgb(train, val, seed, params, feats=feats, weighted=weighted)
        rows.append({"held_out": alloy, "tests": int(counts[alloy]), "rows": len(test),
                     "rmse": rmse(test["log_dadN"], predict_xgb(b, test, feats))})
    return pd.DataFrame(rows)


def bias_report(frame, y_pred_log, by="R_ratio"):
    """Mean error (measured minus predicted), RMSE and factor-of-2 coverage, by group."""
    d = frame.assign(pred=y_pred_log)
    d["err"] = d["log_dadN"] - d["pred"]
    d["within2"] = d["err"].abs() <= np.log10(2)
    g = d.groupby(by).agg(tests=("Test ID", "nunique"), rows=("err", "size"),
                          bias_log10=("err", "mean"),
                          rmse_log10=("err", lambda e: np.sqrt(np.mean(e ** 2))),
                          within_factor2=("within2", "mean"))
    g["bias_factor"] = 10 ** g["bias_log10"]
    return g


# ----- prediction for new data -----

class CrackGrowthModel:
    """XGBoost model for da/dN, loaded from a saved file, with range warnings."""

    def __init__(self, model_path="xgb_all_alloys.json", ranges_path="training_ranges.json"):
        self.booster = xgb.Booster()
        self.booster.load_model(model_path)
        try:
            with open(ranges_path) as f:
                self.ranges = json.load(f)
        except FileNotFoundError:
            self.ranges = None

    def _features(self, dK_MPa, R_ratio, yield_MPa, is_HAZ=0.0):
        dK, R, Y, H = np.broadcast_arrays(np.atleast_1d(np.asarray(dK_MPa, float)),
                                          np.asarray(R_ratio, float),
                                          np.asarray(yield_MPa, float),
                                          np.asarray(is_HAZ, float))
        if self.ranges:
            self._warn_outside(dK, R, Y)
        return pd.DataFrame({"log_dK": np.log10(dK), "R_ratio": R, "is_HAZ": H,
                             "log_yield": np.log10(Y)})

    def _warn_outside(self, dK, R, Y):
        r = self.ranges
        checks = {"ΔK": (dK, r["dK_MPa"]), "R ratio": (R, r["R_ratio"]),
                  "yield strength": (Y, r["yield_MPa"])}
        for name, (vals, (lo, hi)) in checks.items():
            n = int(np.sum((vals < lo) | (vals > hi)))
            if n:
                warnings.warn(f"{n} point(s) have {name} outside the training range "
                              f"[{lo:.3g}, {hi:.3g}]; predictions there are extrapolations.")

    def predict_log(self, dK_MPa, R_ratio, yield_MPa, is_HAZ=0.0):
        X = self._features(dK_MPa, R_ratio, yield_MPa, is_HAZ)
        return self.booster.predict(xgb.DMatrix(X[FEATS]),
                                    iteration_range=(0, self.booster.best_iteration + 1))

    def predict(self, dK_MPa, R_ratio, yield_MPa, is_HAZ=0.0):
        """da/dN in mm/cycle."""
        return 10 ** self.predict_log(dK_MPa, R_ratio, yield_MPa, is_HAZ)


def predict_spread(models, dK_MPa, R_ratio, yield_MPa, is_HAZ=0.0):
    """Mean and standard deviation of log10(da/dN) across an ensemble of models."""
    preds = np.vstack([m.predict_log(dK_MPa, R_ratio, yield_MPa, is_HAZ) for m in models])
    return preds.mean(axis=0), preds.std(axis=0, ddof=1)
