# -*- coding: utf-8 -*-
"""
Geologically-Inspired and Mutation-Aware Driven Well-Log Density Reconstruction
================================================================================
Implementation of the technical route for paper equations (10)-(20).

Notes
-----
* Well-log data are confidential, so this script uses **random synthetic data**
  only to demonstrate the full technical implementation route. The data itself
  carries no physical meaning, but the workflow, feature engineering, mutation-
  aware mechanism and custom loss function are fully consistent with paper
  equations (10)-(20).
* The core idea is to embed "mutation awareness" as a spatial-smoothness
  regularization term into the XGBoost custom loss function: at formation
  interfaces (strong mutation) the smoothing weight approaches 0 to preserve
  step signals, while in homogeneous zones (weak mutation) inter-depth jumps
  are penalized to suppress noise.
* Loss embedding style: define custom_loss(y_true, y_pred) -> (grad, hess),
  then inject via the sklearn interface XGBRegressor(objective=custom_loss)
  together with .fit(eval_set=...).

Equation reference
------------------
(10) Per-curve first-order absolute gradient : grad_Xk(t) = |Xk(t) - Xk(t-1)|
(11) Comprehensive mutation score (fusion)   : S_anom(t) = max_{k in C} grad_Xk(t)
(12) Min-max normalization to [0,1]          : S(t) = (S_anom - min) / (max - min)
(13) Mutation-aware smoothing weight          : W(t) = 0           if S(t) >= lambda  (strong mutation, zero smoothing)
                                                       1 - S(t)     if S(t) <  lambda  (weak mutation, strong smoothing)
(14) Total objective                          : L = L_data + lambda_s * L_smooth + Omega(f)
(15) Data-fidelity term                       : L_data = sum_i (y_i - yhat_i)^2
(16) Mutation-aware spatial-smoothness penalty: L_smooth = sum_i delta_i * W_i * (yhat_i - yhat_{i-1})^2
(17) Additive output of K trees               : yhat_i = sum_k f_k(x_i)          (XGBoost additive model)
(18) Structural regularization                : Omega(f) = gamma*T + 0.5*lambda*sum_j w_j^2  (XGBoost built-in)
(19) Custom objective first-order grad         : g_i = 2(yhat_i - y_i)
                                                       + 2*lambda_s*[ delta_i  *W_i  *(yhat_i   - yhat_{i-1})
                                                                    - delta_{i+1}*W_{i+1}*(yhat_{i+1} - yhat_i) ]
(20) Custom objective second-order (Hessian)   : h_i = 2 + 2*lambda_s*[ delta_i*W_i + delta_{i+1}*W_{i+1} ]

Here delta_i = 1 when depths i and i-1 belong to the same well, otherwise 0 --
the difference operator is broken at well boundaries.
"""

import numpy as np
import xgboost as xgb
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# 1. Synthetic multi-well log data (random, for workflow demo only)
# ---------------------------------------------------------------------------
def make_synthetic_well(n_points, depth_start, sample_step=0.125):
    """Generate synthetic well-log curves for a single well.

    Returns base responses: DEPTH, GR, AC, RT, CNL, CAL and the target DEN.
    Piecewise constants (simulating formations) + trend + noise are stacked to
    create "step/mutation" structures so the mutation-aware mechanism is
    meaningful.
    """
    depth = depth_start + np.arange(n_points) * sample_step

    # Use several random piecewise constants to simulate lithology beds (steps)
    n_beds = RNG.integers(6, 14)
    bed_edges = np.sort(RNG.choice(np.arange(1, n_points), size=n_beds - 1, replace=False))
    bed_id = np.searchsorted(bed_edges, np.arange(n_points))

    def piecewise(low, high):
        levels = RNG.uniform(low, high, size=n_beds)
        return levels[bed_id]

    # Gamma ray (shale indicator), sonic transit time, resistivity (log scale),
    # neutron, caliper
    gr = piecewise(20, 140) + RNG.normal(0, 4, n_points)
    ac = piecewise(55, 100) + RNG.normal(0, 2, n_points)
    rt = np.exp(piecewise(np.log(1.0), np.log(200.0))) * RNG.lognormal(0, 0.1, n_points)
    cnl = piecewise(5, 40) + RNG.normal(0, 1.5, n_points)
    # Caliper: base + local washout (borehole-enlargement noise) -> single-curve spikes
    cal = 8.5 + RNG.normal(0, 0.1, n_points)
    n_wash = RNG.integers(3, 8)
    for _ in range(n_wash):
        c = RNG.integers(0, n_points)
        w = RNG.integers(3, 12)
        cal[c:c + w] += RNG.uniform(1.5, 4.0)

    # Synthetic density DEN: coupled with porosity (sonic), shale (GR),
    # compaction (depth), etc. + noise
    den = (
        2.65
        - 0.012 * (ac - 55)          # higher sonic (more porosity) -> lower density
        + 0.0015 * (gr - 80)         # shale effect
        + 3.0e-5 * (depth - depth_start)  # compaction trend
        - 0.004 * (cnl - 20)
    )
    den += RNG.normal(0, 0.02, n_points)
    den = np.clip(den, 2.0, 2.95)

    return dict(DEPTH=depth, GR=gr, AC=ac, RT=rt, CNL=cnl, CAL=cal, DEN=den)


# ---------------------------------------------------------------------------
# 2. Preprocessing & geologically-inspired feature engineering
#    (compact implementation of eqs 1-9, providing inputs for eqs 10-20)
# ---------------------------------------------------------------------------
def robust_range_norm(x):
    """Robust range normalization (eq 1): clip-and-map by P5/P95 to suppress
    anomalous spikes such as washouts."""
    p05, p95 = np.percentile(x, 5), np.percentile(x, 95)
    if p95 - p05 < 1e-9:
        return np.zeros_like(x)
    return np.clip((x - p05) / (p95 - p05), 0.0, 1.0)


def rank_pct(x):
    """Relative percentile rank (eq 2): reflects relative development across the
    whole well, removing absolute-depth amplitude bias."""
    order = np.argsort(np.argsort(x))
    return order / (len(x) - 1 + 1e-9)


def first_diff(x):
    """First-order spatial difference (eq 7): captures formation interfaces /
    lithological mutation points."""
    d = np.zeros_like(x)
    d[1:] = x[1:] - x[:-1]
    return d


def rolling_mean(x, win):
    """Local rolling mean (eq 8): extracts the background-field evolution trend."""
    kernel = np.ones(win) / win
    return np.convolve(x, kernel, mode="same")


def local_anomaly_score(x, win):
    """Local spatial anomaly score (eq 9): quantifies formation heterogeneity."""
    mean = rolling_mean(x, win)
    # rolling standard deviation
    sq = np.convolve(x ** 2, np.ones(win) / win, mode="same")
    std = np.sqrt(np.maximum(sq - mean ** 2, 1e-12))
    return np.abs(x - mean) / (std + 1e-9)


def build_features(well, win_pts):
    """Build the model input feature matrix (base responses + petrophysical +
    spatial-evolution features)."""
    gr, ac, rt, cnl, cal, depth = (
        well["GR"], well["AC"], well["RT"], well["CNL"], well["CAL"], well["DEPTH"]
    )

    # --- normalized base responses (eqs 1-2) ---
    gr_n = robust_range_norm(gr)
    ac_n = robust_range_norm(ac)
    rt_n = robust_range_norm(np.log10(np.clip(rt, 1e-3, None)))
    cnl_n = robust_range_norm(cnl)
    cal_n = robust_range_norm(cal)
    depth_n = robust_range_norm(depth)
    gr_rank = rank_pct(gr)

    # --- petrophysical features (eqs 3-6) ---
    gr_min, gr_max = np.percentile(gr, 5), np.percentile(gr, 95)
    vsh = np.clip((gr - gr_min) / (gr_max - gr_min + 1e-9), 0, 1)   # shale content (3)
    dt_ma, dt_f = 55.5, 189.0
    por_ac = np.clip((ac - dt_ma) / (dt_f - dt_ma), 0, 1)            # sonic porosity (4)
    gr_low_proxy = 1.0 - vsh                                         # low-GR purity proxy (5)
    rac_cnl = ac_n / (cnl_n + 1e-3)                                  # sonic-neutron ratio (6)

    # --- spatial-evolution features (eqs 7-9) ---
    feats = {
        "GR_norm": gr_n, "AC_norm": ac_n, "RT_norm": rt_n,
        "CNL_norm": cnl_n, "CAL_norm": cal_n, "Depth_norm": depth_n,
        "GR_rank": gr_rank,
        "Vsh": vsh, "POR_AC": por_ac, "GRlow_proxy": gr_low_proxy, "RAC_CNL": rac_cnl,
    }
    for name, arr in [("GR", gr_n), ("AC", ac_n), ("RT", rt_n), ("CNL", cnl_n)]:
        feats[f"d_{name}"] = first_diff(arr)                        # first difference (7)
        feats[f"m_{name}"] = rolling_mean(arr, win_pts)             # rolling mean (8)
        feats[f"s_{name}"] = local_anomaly_score(arr, win_pts)      # anomaly score (9)

    names = list(feats.keys())
    X = np.column_stack([feats[n] for n in names]).astype(np.float64)
    return X, names, dict(GR_norm=gr_n, AC_norm=ac_n, RT_norm=rt_n)


# ---------------------------------------------------------------------------
# 3. Mutation-aware mechanism (eqs 10-13)
# ---------------------------------------------------------------------------
def comprehensive_mutation_score(ref_curves):
    """Eqs (10)-(11): multi-curve gradient fusion -> comprehensive mutation score.

    ref_curves: dict of reference baseline curves (normalized GR/AC/RT),
    corresponding to the paper's reference set C = {GR, AC, RT}.
    """
    grads = []
    for x in ref_curves.values():
        g = np.zeros_like(x)
        g[1:] = np.abs(x[1:] - x[:-1])      # (10) per-curve first-order absolute gradient
        grads.append(g)
    grads = np.vstack(grads)
    s_anom = grads.max(axis=0)              # (11) cross-curve max -> comprehensive score
    return s_anom


def normalize_score(s_anom):
    """Eq (12): min-max normalize the comprehensive mutation score to [0,1]."""
    lo, hi = s_anom.min(), s_anom.max()
    if hi - lo < 1e-12:
        return np.zeros_like(s_anom)
    return (s_anom - lo) / (hi - lo)


def mutation_aware_weight(s_norm, lam):
    """Eq (13): mutation-aware smoothing weight W_smooth(t).

    strong mutation (S>=lambda) -> W=0      (zero smoothing, fully keep prediction,
                                             preserve interface steps)
    weak mutation   (S< lambda) -> W=1-S    (smoothing inversely scaled by mutation
                                             strength, denoising)
    """
    w = np.where(s_norm >= lam, 0.0, 1.0 - s_norm)
    return w.astype(np.float64)


# ---------------------------------------------------------------------------
# 4. Geologically-constrained XGBoost: custom loss function (eqs 14-20)
# ---------------------------------------------------------------------------
def make_custom_loss(well_id, W, lambda_s):
    """Build a custom loss function directly passable to XGBRegressor(objective=...).

    Implements total objective (14) = data fidelity (15) + lambda_s *
    mutation-aware smoothness (16). The structural regularization Omega (18) is
    handled by XGBoost built-in params (lambda/gamma). The loss returns the
    first-order derivative (19) and second-order derivative (20) w.r.t. the
    current prediction yhat at each boosting round.

    Embedding style mimics the reference code: signature is (y_true, y_pred),
    returning flattened (grad, hess), injected via XGBRegressor(objective=custom_loss).

    well_id : (n,) well index of each sample (used for boundary indicator delta)
    W       : (n,) mutation-aware smoothing weight of each sample (eq 13)
    lambda_s: spatial-smoothness weight (lambda_s in eqs 14/16)
    Note: well_id / W must match the sample order passed to fit (sorted by
          well -> depth) so that adjacent rows are adjacent depths.
    """
    n = len(well_id)
    # delta_i = 1 when i and i-1 are in the same well (difference broken at interface)
    delta = np.zeros(n, dtype=np.float64)
    delta[1:] = (well_id[1:] == well_id[:-1]).astype(np.float64)

    # sklearn API objective signature is (y_true, y_pred), same as reference code
    def custom_loss(y_true, y_pred):
        y = np.asarray(y_true, dtype=np.float64)
        yhat = np.asarray(y_pred, dtype=np.float64)

        # ---- data-fidelity gradient/Hessian (from eq 15) ----
        grad = 2.0 * (yhat - y)                          # first derivative
        hess = np.ones_like(y) * 2.0                     # second derivative

        # ---- mutation-aware spatial-smoothness term (from eq 16, coupling in 19/20) ----
        # backward jump (yhat_i - yhat_{i-1}), weight delta_i * W_i
        back_diff = np.zeros(n)
        back_diff[1:] = yhat[1:] - yhat[:-1]
        wback = delta * W                                # delta_i * W_i

        # forward jump (yhat_{i+1} - yhat_i), weight delta_{i+1} * W_{i+1}
        fwd_diff = np.zeros(n)
        fwd_diff[:-1] = yhat[1:] - yhat[:-1]
        wfwd = np.zeros(n)
        wfwd[:-1] = (delta * W)[1:]                      # delta_{i+1} * W_{i+1}

        # Eq (19): g_i += 2*lambda_s*[ delta_i*W_i*(yhat_i-yhat_{i-1})
        #                            - delta_{i+1}*W_{i+1}*(yhat_{i+1}-yhat_i) ]
        grad = grad + 2.0 * lambda_s * (wback * back_diff - wfwd * fwd_diff)

        # Eq (20): h_i = 2 + 2*lambda_s*[ delta_i*W_i + delta_{i+1}*W_{i+1} ]
        hess = hess + 2.0 * lambda_s * (wback + wfwd)

        # return flattened gradient and diagonal Hessian (same as reference code)
        return grad.flatten(), hess.flatten()

    return custom_loss


# ---------------------------------------------------------------------------
# 5. Leave-One-Well-Out (LOWO) cross-validation training & evaluation
# ---------------------------------------------------------------------------
def main():
    # ---- generate 10 synthetic wells ----
    n_wells = 10
    wells = []
    depth0 = 1710.0
    for w in range(n_wells):
        n_pts = int(RNG.integers(800, 1400))
        wells.append(make_synthetic_well(n_pts, depth_start=depth0))
        depth0 += RNG.uniform(50, 300)

    win_pts = max(3, int(round(1.5 / 0.125)))  # 1.5 m window -> 12 samples (eq 8)

    # ---- build features, target and mutation weight for each well ----
    per_well = []
    for w_idx, well in enumerate(wells):
        X, feat_names, ref = build_features(well, win_pts)
        y = well["DEN"].astype(np.float64)
        # mutation awareness (eqs 10-13): reference set C = {GR, AC, RT}
        s_anom = comprehensive_mutation_score(ref)          # (10)(11)
        s_norm = normalize_score(s_anom)                    # (12)
        per_well.append(dict(X=X, y=y, s_norm=s_norm, wid=w_idx, names=feat_names))

    # ---- hyper-parameters (paper: stable plateau at lambda=0.35, lambda_s=0.3) ----
    lam = 0.35          # mutation threshold lambda (eq 13)
    lambda_s = 0.30     # spatial-smoothness weight lambda_s (eqs 14/16)
    xgb_params = dict(
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,   # column subsampling, avoids overfitting a single sensitive curve
        reg_lambda=1.0,         # lambda in eq 18 (leaf-weight L2)
        gamma=0.0,              # gamma in eq 18 (leaf-count penalty)
        min_child_weight=1.0,
    )
    num_round = 300

    metrics = {"R2": [], "RMSE": [], "MAE": []}
    print("=" * 64)
    print("Leave-One-Well-Out (LOWO) cross-validation")
    print("=" * 64)

    for test_idx in range(n_wells):
        train_parts = [pw for pw in per_well if pw["wid"] != test_idx]
        test_part = per_well[test_idx]

        # training set: concat 9 wells, build well ids and smoothing weights
        # (already sorted by well -> depth)
        X_tr = np.vstack([p["X"] for p in train_parts])
        y_tr = np.concatenate([p["y"] for p in train_parts])
        wid_tr = np.concatenate([np.full(len(p["y"]), p["wid"]) for p in train_parts])
        # mutation-aware smoothing weight W (eq 13)
        W_tr = np.concatenate([mutation_aware_weight(p["s_norm"], lam) for p in train_parts])

        X_te, y_te = test_part["X"], test_part["y"]

        # custom loss (eqs 14-20) injected via XGBRegressor's objective param
        # -- embedding style matches the reference code: objective=custom_loss + .fit(eval_set=...)
        custom_loss = make_custom_loss(wid_tr, W_tr, lambda_s)
        model = xgb.XGBRegressor(
            n_estimators=num_round,
            objective=custom_loss,      # <<< custom loss injection point
            **xgb_params,
        )
        eval_set = [(X_tr, y_tr), (X_te, y_te)]
        model.fit(X_tr, y_tr, eval_set=eval_set, verbose=False)

        # Eq (17): yhat = sum_k f_k(x)
        y_pred = model.predict(X_te)

        r2 = r2_score(y_te, y_pred)
        rmse = np.sqrt(mean_squared_error(y_te, y_pred))
        mae = mean_absolute_error(y_te, y_pred)
        metrics["R2"].append(r2)
        metrics["RMSE"].append(rmse)
        metrics["MAE"].append(mae)
        print(f"  Fold {test_idx + 1:2d} | hold-out Well {test_idx + 1:2d} "
              f"| R2={r2:6.3f}  RMSE={rmse:6.4f}  MAE={mae:6.4f}")

        # save the last-fold model to demonstrate save_model (same as reference code)
        if test_idx == n_wells - 1:
            model.save_model("mutation_aware_xgb_model.json")

    print("-" * 64)
    print(f"  Mean R2  = {np.mean(metrics['R2']):.3f} +/- {np.std(metrics['R2']):.3f}")
    print(f"  Mean RMSE= {np.mean(metrics['RMSE']):.4f} +/- {np.std(metrics['RMSE']):.4f}")
    print(f"  Mean MAE = {np.mean(metrics['MAE']):.4f} +/- {np.std(metrics['MAE']):.4f}")
    print("=" * 64)
    print("Note: data are random synthetic; metrics carry no physical meaning,")
    print("      this only verifies that the eqs (10)-(20) route runs.")


if __name__ == "__main__":
    main()
