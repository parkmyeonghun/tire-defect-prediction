"""타이어 곡선·공정 데이터 피처 엔지니어링.

- baseline: 곡선 shape/scale 통계, 랜드마크, G 잔차, 공정 파라미터, 메타(규격) 피처
- 도메인 정규화: 응력 곡선 스케일을 편평비(Aspect)로 설명되는 부분과 나머지로 분리
- 후보 풀: 교차곡선 관계 피처, 진동·신호분석 스타일 피처
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.fft import rfft
from scipy.signal import hilbert
from sklearn.linear_model import LinearRegression

RANDOM_STATE = 42


# ===================== 1. Baseline (이전 파이프라인, 그대로) =====================
def normalize_curve(arr):
    rng = arr.max(axis=1, keepdims=True) - arr.min(axis=1, keepdims=True)
    rng_safe = np.where(rng == 0, 1e-6, rng)
    shape = (arr - arr.min(axis=1, keepdims=True)) / rng_safe
    return shape, rng.flatten(), arr.min(axis=1).flatten()


def curve_features(shape, scale, base, name, roll_win=8, n_harmonics=3):
    n = shape.shape[1]
    seg = n // 3
    feat = {
        f"{name}_scale": scale, f"{name}_base": base,
        f"{name}_mean": shape.mean(axis=1), f"{name}_std": shape.std(axis=1),
        f"{name}_skew": stats.skew(shape, axis=1), f"{name}_kurt": stats.kurtosis(shape, axis=1),
        f"{name}_slope_early": (shape[:, seg] - shape[:, 0]) / seg,
        f"{name}_slope_mid": (shape[:, 2 * seg] - shape[:, seg]) / seg,
        f"{name}_slope_late": (shape[:, -1] - shape[:, 2 * seg]) / (n - 2 * seg),
    }
    feat[f"{name}_instability"] = pd.DataFrame(shape.T).rolling(roll_win).std().max(axis=0).values
    diffs = np.abs(np.diff(shape, axis=1))
    feat[f"{name}_spike_pos"] = np.argmax(diffs, axis=1) / n
    feat[f"{name}_spike_mag"] = diffs.max(axis=1)
    fft_amp = np.abs(rfft(shape, axis=1))
    for h in range(1, n_harmonics + 1):
        feat[f"{name}_harmonic_{h}"] = fft_amp[:, h]
    return pd.DataFrame(feat)


def build_curve_features(df):
    xcols, ycols, pcols = [f"x{i}" for i in range(256)], [f"y{i}" for i in range(256)], [f"p{i}" for i in range(256)]
    X_curve, Y_curve, P_curve = (df[c].values.astype(float) for c in (xcols, ycols, pcols))
    xs, xsc, xb = normalize_curve(X_curve)
    ys, ysc, yb = normalize_curve(Y_curve)
    ps, psc, pb = normalize_curve(P_curve)
    feats = pd.concat([
        curve_features(xs, xsc, xb, "x"),
        curve_features(ys, ysc, yb, "y"),
        curve_features(ps, psc, pb, "p"),
    ], axis=1)
    return feats, X_curve, Y_curve, P_curve


def landmark_features(df, X_curve, Y_curve):
    Xs = df[[f"X{i}" for i in range(1, 6)]].values.astype(float)
    Ys = df[[f"Y{i}" for i in range(1, 6)]].values.astype(float)
    feat = {}
    for i in range(4):
        feat[f"lm_slope_{i + 1}"] = (Ys[:, i + 1] - Ys[:, i]) / (Xs[:, i + 1] - Xs[:, i] + 1e-6)
    feat["lm_Y_std"] = Ys.std(axis=1)
    feat["lm_Y_mean"] = Ys.mean(axis=1)
    feat["lm_Y_range"] = Ys.max(axis=1) - Ys.min(axis=1)
    feat["lm_X_span"] = Xs[:, -1] - Xs[:, 0]
    mismatch = np.array([np.mean(np.abs(np.interp(Xs[i], X_curve[i], Y_curve[i]) - Ys[i])) for i in range(len(df))])
    feat["lm_curve_mismatch"] = mismatch
    return pd.DataFrame(feat)


def g_residual_features(df):
    G = df[["G1", "G2", "G3", "G4"]].values.astype(float)
    spec = df[["Width", "Aspect", "Inch"]].values.astype(float)
    resid = np.zeros_like(G)
    for j in range(4):
        resid[:, j] = G[:, j] - LinearRegression().fit(spec, G[:, j]).predict(spec)
    out = pd.DataFrame(resid, columns=[f"G{j + 1}_resid" for j in range(4)])
    out["G_norm"] = np.linalg.norm(G, axis=1)
    out["G_resid_norm"] = np.linalg.norm(resid, axis=1)
    return out


def process_param_features(df):
    from sklearn.decomposition import PCA
    feat = {}
    pp_ramp = df[[f"Proc_Param{i}" for i in [1, 2, 3, 4, 5]]].values.astype(float)
    for i in range(4):
        feat[f"pp_ramp_slope_{i + 1}"] = pp_ramp[:, i + 1] - pp_ramp[:, i]
    feat["pp_total_ramp"] = pp_ramp[:, -1] - pp_ramp[:, 0]
    pp_dim = df[[f"Proc_Param{i}" for i in [7, 8, 9, 10, 11]]].values.astype(float)
    pp_dim_std = (pp_dim - pp_dim.mean(axis=0)) / pp_dim.std(axis=0)
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(pp_dim_std)
    feat["pp_dim_pca1"], feat["pp_dim_pca2"] = pca[:, 0], pca[:, 1]
    out = pd.DataFrame(feat)
    out["Proc_Param6"] = df["Proc_Param6"].values
    return out


def target_encode_smooth(cat_col, target, m=10):
    global_mean = target.mean()
    tmp = pd.DataFrame({"cat": cat_col.values, "y": target.values})
    agg = tmp.groupby("cat")["y"].agg(["mean", "count"])
    smooth = (agg["count"] * agg["mean"] + m * global_mean) / (agg["count"] + m)
    return cat_col.map(smooth).astype(float)


def meta_features(df, y):
    return pd.DataFrame({
        "Mass_Pilot": df["Mass_Pilot"].astype(int), "Width": df["Width"].astype(float),
        "Aspect": df["Aspect"].astype(float), "Inch": df["Inch"].astype(float),
        "Width_per_Inch": df["Width"] / df["Inch"], "Aspect_per_Inch": df["Aspect"] / df["Inch"],
        "Width_x_Aspect": df["Width"] * df["Aspect"],
        "Plant_te": target_encode_smooth(df["Plant"], y, m=10),
    })


def build_baseline_matrix(df, y, corr_thresh=0.95, skew_thresh=1.0):
    from sklearn.preprocessing import PowerTransformer
    curve_feats, X_curve, Y_curve, P_curve = build_curve_features(df)
    X_all = pd.concat([
        meta_features(df, y).reset_index(drop=True),
        process_param_features(df).reset_index(drop=True),
        landmark_features(df, X_curve, Y_curve).reset_index(drop=True),
        g_residual_features(df).reset_index(drop=True),
        curve_feats.reset_index(drop=True),
    ], axis=1)
    X_all = pd.get_dummies(X_all, columns=["Proc_Param6"], prefix="pp6")
    cont_cols = [c for c in X_all.columns if not c.startswith("pp6_")]
    skew_cols = X_all[cont_cols].apply(lambda s: stats.skew(s.dropna()))
    skew_cols = skew_cols[abs(skew_cols) > skew_thresh].index.tolist()
    if skew_cols:
        X_all[skew_cols] = PowerTransformer(method="yeo-johnson").fit_transform(X_all[skew_cols])
    corr = X_all.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c] > corr_thresh)]
    return X_all.drop(columns=to_drop), (X_curve, Y_curve, P_curve)


# ===================== 2. 이전에 검증된 candidate_pool (heat/cure/harmonic/bending 등) =====================
def load_reusable_comprehensive_features(comp_path, baseline_cols):
    comp = pd.read_csv(comp_path)
    reuse = [
        "x_total_heat", "y_total_cure", "p_total_impulse", "heat_density", "p_leak_trend", "x_overshoot",
        "x_min_rolling_std", "p_min_rolling_std", "x_instability_z", "p_instability_z",
        "temp_gap_mean", "temp_gap_max", "temp_gap_min",
    ] + [f"Modulus_Harmonic_{h}" for h in range(1, 6)] + [f"Force_Mag_{h}" for h in range(1, 6)]
    reuse = [c for c in reuse if c in comp.columns and c not in baseline_cols]
    return comp[reuse].reset_index(drop=True)


def cross_curve_features(df):
    xcols, ycols, pcols = [f"x{i}" for i in range(256)], [f"y{i}" for i in range(256)], [f"p{i}" for i in range(256)]
    X, Y, P = df[xcols].values.astype(float), df[ycols].values.astype(float), df[pcols].values.astype(float)
    n = X.shape[1]
    peak_idx = np.argmax(Y, axis=1)
    feat = {
        "p_at_y_peak": P[np.arange(len(df)), peak_idx],
        "x_at_y_peak": X[np.arange(len(df)), peak_idx],
        "y_peak_pos": peak_idx / n,
    }
    d2y = np.gradient(np.gradient(Y, axis=1), axis=1)
    d2p = np.gradient(np.gradient(P, axis=1), axis=1)
    feat["y_bending_energy"] = (d2y ** 2).sum(axis=1)
    feat["p_bending_energy"] = (d2p ** 2).sum(axis=1)
    area_before = np.array([Y[i, :peak_idx[i] + 1].sum() for i in range(len(df))])
    area_after = np.array([Y[i, peak_idx[i]:].sum() for i in range(len(df))])
    feat["y_area_ratio_pre_post"] = area_before / (area_after + 1e-6)
    yc, pc = Y - Y.mean(axis=1, keepdims=True), P - P.mean(axis=1, keepdims=True)
    feat["y_p_correlation"] = (yc * pc).sum(axis=1) / (np.linalg.norm(yc, axis=1) * np.linalg.norm(pc, axis=1) + 1e-9)
    feat["y_p_peak_lag"] = (np.argmax(Y, axis=1) - np.argmax(P, axis=1)) / n
    return pd.DataFrame(feat)


# ===================== 3. 신규: 진동/신호분석 스타일 피처 =====================
def vibration_style_features(raw_curve, name, thresh_pct=75):
    n = raw_curve.shape[1]
    rms = np.sqrt((raw_curve ** 2).mean(axis=1))
    mean_abs = np.abs(raw_curve).mean(axis=1)
    peak = np.abs(raw_curve).max(axis=1)

    crest_factor = peak / (rms + 1e-9)             # 피크가 RMS 대비 얼마나 튀는가
    impulse_factor = peak / (mean_abs + 1e-9)       # 피크가 평균 대비 얼마나 튀는가
    shape_factor = rms / (mean_abs + 1e-9)          # 파형이 얼마나 뾰족한가(RMS/평균)

    d1 = np.gradient(raw_curve, axis=1)
    d2 = np.gradient(d1, axis=1)
    jerk = np.gradient(d2, axis=1)                  # 3차 미분 (변화의 변화의 변화 -> 급변 감지)
    max_jerk = np.abs(jerk).max(axis=1)
    jerk_energy = (jerk ** 2).sum(axis=1)

    thresh = np.percentile(raw_curve, thresh_pct, axis=1, keepdims=True)
    contact_duration = (raw_curve > thresh).sum(axis=1)   # 임계값 넘는 구간 길이(포인트 수)

    fft_power = np.abs(rfft(raw_curve, axis=1)) ** 2
    freqs = np.arange(fft_power.shape[1])
    spec_centroid = (freqs * fft_power).sum(axis=1) / (fft_power.sum(axis=1) + 1e-9)  # 에너지 중심 주파수
    geo_mean = np.exp(np.log(fft_power + 1e-12).mean(axis=1))
    arith_mean = fft_power.mean(axis=1)
    spec_flatness = geo_mean / (arith_mean + 1e-9)   # 스펙트럼이 평평한가(노이즈성) vs 뾰족한가(주기성)
    dominant_power = fft_power[:, 1:].max(axis=1)
    total_power = fft_power[:, 1:].sum(axis=1) + 1e-9
    harmonic_dominance = dominant_power / total_power  # 특정 조화성분이 전체 에너지를 얼마나 지배하는가

    env = np.abs(hilbert(raw_curve, axis=1))         # envelope (포락선)
    env_mean, env_std = env.mean(axis=1), env.std(axis=1)

    return pd.DataFrame({
        f"{name}_crest_factor": crest_factor, f"{name}_impulse_factor": impulse_factor,
        f"{name}_shape_factor": shape_factor, f"{name}_max_jerk": max_jerk,
        f"{name}_jerk_energy": jerk_energy, f"{name}_contact_duration": contact_duration,
        f"{name}_spec_centroid": spec_centroid, f"{name}_spec_flatness": spec_flatness,
        f"{name}_harmonic_dominance": harmonic_dominance,
        f"{name}_env_mean": env_mean, f"{name}_env_std": env_std,
    })


def build_vibration_block(curves):
    X_curve, Y_curve, P_curve = curves
    return pd.concat([
        vibration_style_features(X_curve, "x"),
        vibration_style_features(Y_curve, "y"),
        vibration_style_features(P_curve, "p"),
    ], axis=1)


# ===================== 4. GRU 임베딩 재사용 (v8 파일에서 gru_* 만 안전하게 추출) =====================
def load_gru_embeddings(v8_path, n_rows):
    v8 = pd.read_csv(v8_path)
    gru_cols = [c for c in v8.columns if c.startswith("gru_")]
    gru = v8[gru_cols].iloc[:n_rows].reset_index(drop=True)  # 전 구간 NaN 없음 확인됨
    assert gru.isna().sum().sum() == 0, "gru_* 컬럼에 NaN이 있습니다 - 원본 파일을 다시 확인하세요"
    return gru


# ===================== 도메인 정규화: 곡선 스케일 ~ 편평비 =====================
def aspect_normalized_scale(df):
    """응력(y)·변형률(x) 곡선 스케일은 편평비(Aspect)와 강하게 상관(r≈0.90)한다.
    규격 차이로 설명되는 성분을 회귀로 제거한 잔차와 비율을 피처로 사용해,
    같은 규격 안에서의 '비정상적인' 곡선 크기를 드러낸다.
    """
    out = {}
    aspect = df[["Aspect"]].values.astype(float)
    for name in ("x", "y"):
        curve = df[[f"{name}{i}" for i in range(256)]].values.astype(float)
        scale = curve.max(axis=1) - curve.min(axis=1)
        fit = LinearRegression().fit(aspect, scale)
        out[f"{name}_scale_aspect_resid"] = scale - fit.predict(aspect)
        out[f"{name}_scale_per_aspect"] = scale / (aspect[:, 0] + 1e-6)
    return pd.DataFrame(out)
