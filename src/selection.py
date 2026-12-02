"""피처 채택·폐기 판단: 폴드 평균 중요도, K-sweep, 반복 교차검증 paired t-test."""
import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from lightgbm import LGBMClassifier
import xgboost as xgb

RANDOM_STATE = 42


def get_models(use_gpu=False):
    lgbm_params = dict(n_estimators=300, max_depth=4, learning_rate=0.05,
                       subsample=0.8, colsample_bytree=0.8,
                       random_state=RANDOM_STATE, verbosity=-1)
    xgb_params = dict(n_estimators=300, max_depth=4, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8,
                      random_state=RANDOM_STATE, eval_metric="auc",
                      tree_method="hist", device="cuda" if use_gpu else "cpu")
    if use_gpu:
        lgbm_params["device"] = "gpu"
    return {"LightGBM": LGBMClassifier(**lgbm_params), "XGBoost": xgb.XGBClassifier(**xgb_params)}


def get_averaged_importance(X, y, model_name, use_gpu, n_splits=5, n_repeats=3):
    imp_sum = pd.Series(0.0, index=X.columns)
    for seed in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for train_idx, _ in skf.split(X, y):
            model = get_models(use_gpu)[model_name]
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            imp_sum += pd.Series(model.feature_importances_, index=X.columns)
    return (imp_sum / (n_splits * n_repeats)).sort_values(ascending=False)


def run_cv_auc(X, y, use_gpu, seed=RANDOM_STATE):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return {name: roc_auc_score(y, cross_val_predict(model, X, y, cv=skf, method="predict_proba")[:, 1])
            for name, model in get_models(use_gpu).items()}


def repeated_paired_check(X_base, X_cand, y, model_name, use_gpu, n_repeats=10):
    base_aucs, cand_aucs = [], []
    for seed in range(n_repeats):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        proba_b = cross_val_predict(get_models(use_gpu)[model_name], X_base, y, cv=skf, method="predict_proba")[:, 1]
        proba_c = cross_val_predict(get_models(use_gpu)[model_name], X_cand, y, cv=skf, method="predict_proba")[:, 1]
        base_aucs.append(roc_auc_score(y, proba_b))
        cand_aucs.append(roc_auc_score(y, proba_c))
    base_aucs, cand_aucs = np.array(base_aucs), np.array(cand_aucs)
    diff = cand_aucs - base_aucs
    _, p_val = sps.ttest_rel(cand_aucs, base_aucs)
    print(f"[{model_name}] baseline={base_aucs.mean():.4f} candidate={cand_aucs.mean():.4f} "
          f"평균차이={diff.mean():+.4f}(+/-{diff.std():.4f}) p={p_val:.4f}")
    return diff


def rank_candidates(X_base, candidate_pool, y, use_gpu=False):
    """두 모델의 폴드 평균 중요도 순위를 평균해 후보 피처를 정렬한다."""
    X_full = pd.concat([X_base.reset_index(drop=True), candidate_pool.reset_index(drop=True)], axis=1)
    imp_lgbm = get_averaged_importance(X_full, y, "LightGBM", use_gpu)
    imp_xgb = get_averaged_importance(X_full, y, "XGBoost", use_gpu)
    rank = pd.DataFrame({"lgbm_rank": imp_lgbm.rank(ascending=False),
                         "xgb_rank": imp_xgb.rank(ascending=False)}).loc[candidate_pool.columns]
    rank["avg_rank"] = rank.mean(axis=1)
    return rank.sort_values("avg_rank").index.tolist()


def k_sweep(X_base, candidate_pool, ranked_cols, y, ks=(0, 5, 10, 15, 20, 30, 40, 60, 80), use_gpu=False):
    """상위 K개 후보를 추가했을 때의 5-Fold AUC를 K별로 기록한다."""
    rows = []
    for k in ks:
        X = pd.concat([X_base.reset_index(drop=True),
                       candidate_pool[ranked_cols[:k]].reset_index(drop=True)], axis=1)
        aucs = run_cv_auc(X, y, use_gpu)
        rows.append({"K": k, **aucs})
        print(f"K={k:3d}  " + "  ".join(f"{m}={v:.4f}" for m, v in aucs.items()))
    return pd.DataFrame(rows)
