# -*- coding: utf-8 -*-
"""
Geologically-Inspired and Mutation-Aware Driven Well-Log Density Reconstruction
================================================================================
基于地质启发与突变感知的测井密度重构方法 —— 论文公式 (10)-(20) 的技术路线实现。

说明
----
* 测井数据保密，本脚本使用 **随机合成数据** 仅用于演示完整的技术实现路线，
  数据本身没有物理意义，但流程、特征工程、突变感知机制以及自定义损失函数
  与论文公式 (10)-(20) 完全一致。
* 核心是把"突变感知"作为一个空间平滑正则项嵌入到 XGBoost 的自定义损失函数
  (custom loss / objective) 中：在地层界面处(强突变)平滑权重趋于 0，保留台阶信号；
  在均质段(弱突变)对相邻深度跳变进行惩罚，抑制噪声。
* 损失嵌入方式：定义 custom_loss(y_true, y_pred) -> (grad, hess)，
  再通过 sklearn 接口 XGBRegressor(objective=custom_loss) + .fit(eval_set=...) 注入。

公式对照
--------
(10) 单曲线一阶绝对梯度        : grad_Xk(t) = |Xk(t) - Xk(t-1)|
(11) 综合突变得分(多曲线融合)  : S_anom(t) = max_{k in C} grad_Xk(t)
(12) 归一化到 [0,1]           : S(t) = (S_anom - min) / (max - min)
(13) 突变感知平滑权重          : W(t) = 0           if S(t) >= lambda   (强突变，零平滑)
                                       1 - S(t)     if S(t) <  lambda   (弱突变，强平滑)
(14) 总目标                   : L = L_data + lambda_s * L_smooth + Omega(f)
(15) 数据保真项               : L_data = sum_i (y_i - yhat_i)^2
(16) 突变感知空间平滑惩罚      : L_smooth = sum_i delta_i * W_i * (yhat_i - yhat_{i-1})^2
(17) K 棵树相加输出           : yhat_i = sum_k f_k(x_i)             (XGBoost 加法模型)
(18) 结构正则                 : Omega(f) = gamma*T + 0.5*lambda*sum_j w_j^2   (XGBoost 内建)
(19) 自定义目标一阶导(梯度)    : g_i = 2(yhat_i - y_i)
                                      + 2*lambda_s*[ delta_i  *W_i  *(yhat_i   - yhat_{i-1})
                                                   - delta_{i+1}*W_{i+1}*(yhat_{i+1} - yhat_i) ]
(20) 自定义目标二阶导(Hessian) : h_i = 2 + 2*lambda_s*[ delta_i*W_i + delta_{i+1}*W_{i+1} ]

其中 delta_i = 1 当深度 i 与 i-1 属于同一口井，否则 0 —— 在井边界处断开差分算子。
"""

import numpy as np
import xgboost as xgb
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# 1. 合成多井测井数据（随机，仅演示流程）
# ---------------------------------------------------------------------------
def make_synthetic_well(n_points, depth_start, sample_step=0.125):
    """生成单井的合成测井曲线。

    返回基础响应: DEPTH, GR, AC, RT, CNL, CAL 以及目标 DEN。
    通过叠加分段常数(模拟地层)+ 趋势 + 噪声来制造"台阶/突变"结构，
    使突变感知机制有意义。
    """
    depth = depth_start + np.arange(n_points) * sample_step

    # 用若干随机分段常数模拟不同岩性段（制造界面/台阶）
    n_beds = RNG.integers(6, 14)
    bed_edges = np.sort(RNG.choice(np.arange(1, n_points), size=n_beds - 1, replace=False))
    bed_id = np.searchsorted(bed_edges, np.arange(n_points))

    def piecewise(low, high):
        levels = RNG.uniform(low, high, size=n_beds)
        return levels[bed_id]

    # 伽马（泥质含量指示），声波时差，电阻率(对数尺度)，中子，井径
    gr = piecewise(20, 140) + RNG.normal(0, 4, n_points)
    ac = piecewise(55, 100) + RNG.normal(0, 2, n_points)
    rt = np.exp(piecewise(np.log(1.0), np.log(200.0))) * RNG.lognormal(0, 0.1, n_points)
    cnl = piecewise(5, 40) + RNG.normal(0, 1.5, n_points)
    # 井径：基础 + 局部扩径(洗井噪声) —— 制造单曲线异常尖峰
    cal = 8.5 + RNG.normal(0, 0.1, n_points)
    n_wash = RNG.integers(3, 8)
    for _ in range(n_wash):
        c = RNG.integers(0, n_points)
        w = RNG.integers(3, 12)
        cal[c:c + w] += RNG.uniform(1.5, 4.0)

    # 合成密度 DEN：与孔隙度(声波)、泥质(GR)、压实(深度)等耦合 + 噪声
    den = (
        2.65
        - 0.012 * (ac - 55)          # 声波越大(孔隙越大) 密度越低
        + 0.0015 * (gr - 80)         # 泥质影响
        + 3.0e-5 * (depth - depth_start)  # 压实趋势
        - 0.004 * (cnl - 20)
    )
    den += RNG.normal(0, 0.02, n_points)
    den = np.clip(den, 2.0, 2.95)

    return dict(DEPTH=depth, GR=gr, AC=ac, RT=rt, CNL=cnl, CAL=cal, DEN=den)


# ---------------------------------------------------------------------------
# 2. 数据预处理与地质启发特征工程（公式 1-9 的精简实现，为 10-20 提供输入）
# ---------------------------------------------------------------------------
def robust_range_norm(x):
    """鲁棒区间归一化(公式 1): 用 P5/P95 截断后映射，抑制扩径等异常尖峰。"""
    p05, p95 = np.percentile(x, 5), np.percentile(x, 95)
    if p95 - p05 < 1e-9:
        return np.zeros_like(x)
    return np.clip((x - p05) / (p95 - p05), 0.0, 1.0)


def rank_pct(x):
    """相对百分位排名(公式 2): 反映全井相对发育程度，消除绝对深度幅度偏置。"""
    order = np.argsort(np.argsort(x))
    return order / (len(x) - 1 + 1e-9)


def first_diff(x):
    """一阶空间差分(公式 7): 捕捉地层界面/岩性突变点。"""
    d = np.zeros_like(x)
    d[1:] = x[1:] - x[:-1]
    return d


def rolling_mean(x, win):
    """局部滑动均值(公式 8): 提取背景场演化趋势。"""
    kernel = np.ones(win) / win
    return np.convolve(x, kernel, mode="same")


def local_anomaly_score(x, win):
    """局部空间异常得分(公式 9): 量化地层非均质强度。"""
    mean = rolling_mean(x, win)
    # 滑动标准差
    sq = np.convolve(x ** 2, np.ones(win) / win, mode="same")
    std = np.sqrt(np.maximum(sq - mean ** 2, 1e-12))
    return np.abs(x - mean) / (std + 1e-9)


def build_features(well, win_pts):
    """构建模型输入特征矩阵（基础响应 + 岩石物理 + 空间演化特征）。"""
    gr, ac, rt, cnl, cal, depth = (
        well["GR"], well["AC"], well["RT"], well["CNL"], well["CAL"], well["DEPTH"]
    )

    # --- 归一化基础响应（公式 1-2）---
    gr_n = robust_range_norm(gr)
    ac_n = robust_range_norm(ac)
    rt_n = robust_range_norm(np.log10(np.clip(rt, 1e-3, None)))
    cnl_n = robust_range_norm(cnl)
    cal_n = robust_range_norm(cal)
    depth_n = robust_range_norm(depth)
    gr_rank = rank_pct(gr)

    # --- 岩石物理特征（公式 3-6）---
    gr_min, gr_max = np.percentile(gr, 5), np.percentile(gr, 95)
    vsh = np.clip((gr - gr_min) / (gr_max - gr_min + 1e-9), 0, 1)   # 泥质含量(3)
    dt_ma, dt_f = 55.5, 189.0
    por_ac = np.clip((ac - dt_ma) / (dt_f - dt_ma), 0, 1)            # 声波孔隙度(4)
    gr_low_proxy = 1.0 - vsh                                         # 低伽马纯度指示(5)
    rac_cnl = ac_n / (cnl_n + 1e-3)                                  # 声波-中子比(6)

    # --- 空间演化特征（公式 7-9）---
    feats = {
        "GR_norm": gr_n, "AC_norm": ac_n, "RT_norm": rt_n,
        "CNL_norm": cnl_n, "CAL_norm": cal_n, "Depth_norm": depth_n,
        "GR_rank": gr_rank,
        "Vsh": vsh, "POR_AC": por_ac, "GRlow_proxy": gr_low_proxy, "RAC_CNL": rac_cnl,
    }
    for name, arr in [("GR", gr_n), ("AC", ac_n), ("RT", rt_n), ("CNL", cnl_n)]:
        feats[f"d_{name}"] = first_diff(arr)                        # 一阶差分(7)
        feats[f"m_{name}"] = rolling_mean(arr, win_pts)             # 滑动均值(8)
        feats[f"s_{name}"] = local_anomaly_score(arr, win_pts)      # 异常得分(9)

    names = list(feats.keys())
    X = np.column_stack([feats[n] for n in names]).astype(np.float64)
    return X, names, dict(GR_norm=gr_n, AC_norm=ac_n, RT_norm=rt_n)


# ---------------------------------------------------------------------------
# 3. 突变感知机制（公式 10-13）
# ---------------------------------------------------------------------------
def comprehensive_mutation_score(ref_curves):
    """公式 (10)-(11): 多曲线梯度融合得到综合突变得分。

    ref_curves: dict，参考基线曲线(归一化 GR/AC/RT)，对应论文参考集 C = {GR, AC, RT}。
    """
    grads = []
    for x in ref_curves.values():
        g = np.zeros_like(x)
        g[1:] = np.abs(x[1:] - x[:-1])      # (10) 单曲线一阶绝对梯度
        grads.append(g)
    grads = np.vstack(grads)
    s_anom = grads.max(axis=0)              # (11) 跨曲线取最大 -> 综合突变得分
    return s_anom


def normalize_score(s_anom):
    """公式 (12): 将综合突变得分 min-max 归一化到 [0,1]。"""
    lo, hi = s_anom.min(), s_anom.max()
    if hi - lo < 1e-12:
        return np.zeros_like(s_anom)
    return (s_anom - lo) / (hi - lo)


def mutation_aware_weight(s_norm, lam):
    """公式 (13): 突变感知平滑权重 W_smooth(t)。

    强突变(S>=lambda)  -> W=0       (零平滑，完全保留预测，保护界面台阶)
    弱突变(S< lambda)  -> W=1-S     (按突变强度反比平滑，去噪)
    """
    w = np.where(s_norm >= lam, 0.0, 1.0 - s_norm)
    return w.astype(np.float64)


# ---------------------------------------------------------------------------
# 4. 几何约束 XGBoost 架构：自定义损失函数（公式 14-20）
# ---------------------------------------------------------------------------
def make_custom_loss(well_id, W, lambda_s):
    """构造可直接传给 XGBRegressor(objective=...) 的自定义损失函数。

    实现总目标 (14) = 数据保真 (15) + lambda_s * 突变感知平滑 (16)。
    结构正则 Omega (18) 由 XGBoost 内建参数 (lambda/gamma) 处理。
    损失函数在每轮 boosting 返回相对当前预测 yhat 的一阶导 (19) 与二阶导 (20)。

    嵌入方式模仿参考代码：函数签名为 (y_true, y_pred)，返回展平后的
    (grad, hess)，再通过 XGBRegressor(objective=custom_loss) 注入。

    well_id : (n,) 每个采样点所属井编号（用于井边界指示 delta）
    W       : (n,) 每个采样点的突变感知平滑权重 (公式 13)
    lambda_s: 空间平滑权重(公式 14/16 中的 lambda_s)
    注意：well_id / W 必须与传入 fit 的训练样本顺序一致(已按 井->深度 排序)，
          使相邻行即相邻深度。
    """
    n = len(well_id)
    # delta_i = 1 当 i 与 i-1 同井（界面处差分被断开）
    delta = np.zeros(n, dtype=np.float64)
    delta[1:] = (well_id[1:] == well_id[:-1]).astype(np.float64)

    # sklearn API 的 objective 签名为 (y_true, y_pred)，与参考代码一致
    def custom_loss(y_true, y_pred):
        y = np.asarray(y_true, dtype=np.float64)
        yhat = np.asarray(y_pred, dtype=np.float64)

        # ---- 数据保真项梯度/Hessian（来自公式 15）----
        grad = 2.0 * (yhat - y)                          # 一阶导
        hess = np.ones_like(y) * 2.0                     # 二阶导

        # ---- 突变感知空间平滑项（来自公式 16，对应 19/20 的耦合项）----
        # 后向跳变 (yhat_i - yhat_{i-1})，权重 delta_i * W_i
        back_diff = np.zeros(n)
        back_diff[1:] = yhat[1:] - yhat[:-1]
        wback = delta * W                                # delta_i * W_i

        # 前向跳变 (yhat_{i+1} - yhat_i)，权重 delta_{i+1} * W_{i+1}
        fwd_diff = np.zeros(n)
        fwd_diff[:-1] = yhat[1:] - yhat[:-1]
        wfwd = np.zeros(n)
        wfwd[:-1] = (delta * W)[1:]                      # delta_{i+1} * W_{i+1}

        # 公式 (19): g_i += 2*lambda_s*[ delta_i*W_i*(yhat_i-yhat_{i-1})
        #                              - delta_{i+1}*W_{i+1}*(yhat_{i+1}-yhat_i) ]
        grad = grad + 2.0 * lambda_s * (wback * back_diff - wfwd * fwd_diff)

        # 公式 (20): h_i = 2 + 2*lambda_s*[ delta_i*W_i + delta_{i+1}*W_{i+1} ]
        hess = hess + 2.0 * lambda_s * (wback + wfwd)

        # 返回展平的梯度与对角 Hessian（与参考代码一致）
        return grad.flatten(), hess.flatten()

    return custom_loss


# ---------------------------------------------------------------------------
# 5. 留一井交叉验证 (Leave-One-Well-Out) 训练与评估
# ---------------------------------------------------------------------------
def main():
    # ---- 生成 10 口合成井 ----
    n_wells = 10
    wells = []
    depth0 = 1710.0
    for w in range(n_wells):
        n_pts = int(RNG.integers(800, 1400))
        wells.append(make_synthetic_well(n_pts, depth_start=depth0))
        depth0 += RNG.uniform(50, 300)

    win_pts = max(3, int(round(1.5 / 0.125)))  # 1.5 m 窗口 -> 12 个采样点(公式 8)

    # ---- 构建每口井的特征、目标、突变权重 ----
    per_well = []
    for w_idx, well in enumerate(wells):
        X, feat_names, ref = build_features(well, win_pts)
        y = well["DEN"].astype(np.float64)
        # 突变感知(公式 10-13)：参考集 C = {GR, AC, RT}
        s_anom = comprehensive_mutation_score(ref)          # (10)(11)
        s_norm = normalize_score(s_anom)                    # (12)
        per_well.append(dict(X=X, y=y, s_norm=s_norm, wid=w_idx, names=feat_names))

    # ---- 超参数（论文：lambda=0.35, lambda_s=0.3 的稳定平台）----
    lam = 0.35          # 突变识别阈值 lambda (公式 13)
    lambda_s = 0.30     # 空间平滑权重 lambda_s (公式 14/16)
    xgb_params = dict(
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,   # 列采样，防止过拟合单一敏感曲线
        reg_lambda=1.0,         # 公式 18 中的 lambda (叶子权重 L2)
        gamma=0.0,              # 公式 18 中的 gamma (叶子数惩罚)
        min_child_weight=1.0,
    )
    num_round = 300

    metrics = {"R2": [], "RMSE": [], "MAE": []}
    print("=" * 64)
    print("留一井交叉验证 (Leave-One-Well-Out, LOWO)")
    print("=" * 64)

    for test_idx in range(n_wells):
        train_parts = [pw for pw in per_well if pw["wid"] != test_idx]
        test_part = per_well[test_idx]

        # 训练集：拼接 9 口井，并构造井编号与平滑权重(已按井->深度排序)
        X_tr = np.vstack([p["X"] for p in train_parts])
        y_tr = np.concatenate([p["y"] for p in train_parts])
        wid_tr = np.concatenate([np.full(len(p["y"]), p["wid"]) for p in train_parts])
        # 突变感知平滑权重 W (公式 13)
        W_tr = np.concatenate([mutation_aware_weight(p["s_norm"], lam) for p in train_parts])

        X_te, y_te = test_part["X"], test_part["y"]

        # 自定义损失(公式 14-20) 通过 XGBRegressor 的 objective 参数注入
        # —— 嵌入方式与参考代码一致：objective=custom_loss + .fit(eval_set=...)
        custom_loss = make_custom_loss(wid_tr, W_tr, lambda_s)
        model = xgb.XGBRegressor(
            n_estimators=num_round,
            objective=custom_loss,      # <<< 自定义损失嵌入点
            **xgb_params,
        )
        eval_set = [(X_tr, y_tr), (X_te, y_te)]
        model.fit(X_tr, y_tr, eval_set=eval_set, verbose=False)

        # 公式 (17): yhat = sum_k f_k(x)
        y_pred = model.predict(X_te)

        r2 = r2_score(y_te, y_pred)
        rmse = np.sqrt(mean_squared_error(y_te, y_pred))
        mae = mean_absolute_error(y_te, y_pred)
        metrics["R2"].append(r2)
        metrics["RMSE"].append(rmse)
        metrics["MAE"].append(mae)
        print(f"  Fold {test_idx + 1:2d} | hold-out Well {test_idx + 1:2d} "
              f"| R2={r2:6.3f}  RMSE={rmse:6.4f}  MAE={mae:6.4f}")

        # 保存最后一折模型，演示 save_model（与参考代码一致）
        if test_idx == n_wells - 1:
            model.save_model("mutation_aware_xgb_model.json")

    print("-" * 64)
    print(f"  Mean R2  = {np.mean(metrics['R2']):.3f} ± {np.std(metrics['R2']):.3f}")
    print(f"  Mean RMSE= {np.mean(metrics['RMSE']):.4f} ± {np.std(metrics['RMSE']):.4f}")
    print(f"  Mean MAE = {np.mean(metrics['MAE']):.4f} ± {np.std(metrics['MAE']):.4f}")
    print("=" * 64)
    print("注: 数据为随机合成，指标无物理意义，仅验证公式(10)-(20)技术路线可运行。")


if __name__ == "__main__":
    main()
