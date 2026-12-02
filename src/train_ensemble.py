"""5개 모델 Optuna 튜닝 + OOF 가중 앙상블.

불균형 처리(BorderlineSMOTE)는 교차검증의 학습 폴드 안에서만 적용해 평가 누수를 막는다.
"""
import subprocess
import warnings

import numpy as np
import pandas as pd
import optuna
import xgboost as xgb
from catboost import CatBoostClassifier
from imblearn.over_sampling import BorderlineSMOTE
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

RANDOM_STATE = 42
N_SPLITS = 5
N_TRIALS = 40


def check_gpu():
    try:
        return subprocess.run(["nvidia-smi"], capture_output=True, text=True).returncode == 0
    except FileNotFoundError:
        return False


USE_GPU = check_gpu()


# ===================== 1. fold 안에서만 SMOTE 적용하는 평가 함수 =====================
def cv_score_with_smote(model_fn, X, y, n_splits=N_SPLITS, seed=RANDOM_STATE, return_oof=False):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for train_idx, val_idx in skf.split(X, y):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_val = X.iloc[val_idx]

        X_tr_res, y_tr_res = BorderlineSMOTE(random_state=seed).fit_resample(X_tr, y_tr)

        model = model_fn()
        model.fit(X_tr_res, y_tr_res)
        oof[val_idx] = model.predict_proba(X_val)[:, 1]

    auc = roc_auc_score(y, oof)
    if return_oof:
        return auc, oof
    return auc


# ===================== 2. 모델별 Optuna 튜닝 =====================
def tune_lgbm(X, y):
    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 500),
            num_leaves=trial.suggest_int("num_leaves", 15, 127),
            max_depth=trial.suggest_int("max_depth", 3, 10),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 5, 50),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            random_state=RANDOM_STATE, verbosity=-1,
        )
        if USE_GPU:
            params["device"] = "gpu"
        model_fn = lambda: LGBMClassifier(**params)
        return cv_score_with_smote(model_fn, X, y)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    print(f"[LightGBM] best AUC={study.best_value:.4f}  params={study.best_params}")
    return study.best_params


def tune_xgb(X, y):
    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 500),
            max_depth=trial.suggest_int("max_depth", 3, 10),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 20),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            gamma=trial.suggest_float("gamma", 1e-3, 5.0, log=True),
            random_state=RANDOM_STATE, eval_metric="auc",
        )
        if USE_GPU:
            params["tree_method"] = "hist"
            params["device"] = "cuda"
        else:
            params["tree_method"] = "hist"
            params["device"] = "cpu"
        model_fn = lambda: xgb.XGBClassifier(**params)
        return cv_score_with_smote(model_fn, X, y)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    print(f"[XGBoost] best AUC={study.best_value:.4f}  params={study.best_params}")
    return study.best_params


def tune_catboost(X, y):
    def objective(trial):
        params = dict(
            iterations=trial.suggest_int("iterations", 100, 500),
            depth=trial.suggest_int("depth", 3, 10),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
            bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 1.0),
            random_state=RANDOM_STATE, verbose=False,
        )
        if USE_GPU:
            params["task_type"] = "GPU"
            params["devices"] = "0"
        model_fn = lambda: CatBoostClassifier(**params)
        return cv_score_with_smote(model_fn, X, y)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    print(f"[CatBoost] best AUC={study.best_value:.4f}  params={study.best_params}")
    return study.best_params


def tune_rf(X, y):
    # RandomForest는 사이킷런 구현이라 GPU 미지원 (CPU로 실행됨)
    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 100, 500),
            max_depth=trial.suggest_int("max_depth", 3, 20),
            min_samples_split=trial.suggest_int("min_samples_split", 2, 20),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
            max_features=trial.suggest_float("max_features", 0.3, 1.0),
            random_state=RANDOM_STATE, n_jobs=-1,
        )
        model_fn = lambda: RandomForestClassifier(**params)
        return cv_score_with_smote(model_fn, X, y)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    print(f"[RandomForest] best AUC={study.best_value:.4f}  params={study.best_params}")
    return study.best_params


def tune_logreg(X, y):
    # 스케일에 민감하므로 파이프라인 안에서 표준화 후 학습
    def objective(trial):
        C = trial.suggest_float("C", 1e-3, 10.0, log=True)
        penalty = trial.suggest_categorical("penalty", ["l1", "l2"])
        solver = "liblinear"

        def model_fn():
            from sklearn.pipeline import make_pipeline
            return make_pipeline(
                StandardScaler(),
                LogisticRegression(C=C, penalty=penalty, solver=solver,
                                    random_state=RANDOM_STATE, max_iter=2000),
            )
        return cv_score_with_smote(model_fn, X, y)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    print(f"[LogisticRegression] best AUC={study.best_value:.4f}  params={study.best_params}")
    return study.best_params


# ===================== 3. 튜닝된 최적 파라미터로 모델 팩토리 생성 =====================
def build_model_factories(best_params):
    def lgbm_fn():
        p = dict(best_params["lgbm"])
        p.update(random_state=RANDOM_STATE, verbosity=-1)
        if USE_GPU:
            p["device"] = "gpu"
        return LGBMClassifier(**p)

    def xgb_fn():
        p = dict(best_params["xgb"])
        p.update(random_state=RANDOM_STATE, eval_metric="auc")
        if USE_GPU:
            p["tree_method"] = "hist"
            p["device"] = "cuda"
        else:
            p["tree_method"] = "hist"
            p["device"] = "cpu"
        return xgb.XGBClassifier(**p)

    def cat_fn():
        p = dict(best_params["catboost"])
        p.update(random_state=RANDOM_STATE, verbose=False)
        if USE_GPU:
            p["task_type"] = "GPU"
            p["devices"] = "0"
        return CatBoostClassifier(**p)

    def rf_fn():
        p = dict(best_params["rf"])
        p.update(random_state=RANDOM_STATE, n_jobs=-1)
        return RandomForestClassifier(**p)

    def logreg_fn():
        from sklearn.pipeline import make_pipeline
        p = dict(best_params["logreg"])
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=p["C"], penalty=p["penalty"], solver="liblinear",
                                random_state=RANDOM_STATE, max_iter=2000),
        )

    return {
        "LightGBM": lgbm_fn, "XGBoost": xgb_fn, "CatBoost": cat_fn,
        "RandomForest": rf_fn, "LogisticRegression": logreg_fn,
    }


# ===================== 4. OOF 예측 수집 + 앙상블 가중치 최적화 =====================
def get_all_oof(model_factories, X, y, n_splits=N_SPLITS, seed=RANDOM_STATE):
    oof_dict = {}
    for name, fn in model_factories.items():
        auc, oof = cv_score_with_smote(fn, X, y, n_splits=n_splits, seed=seed, return_oof=True)
        oof_dict[name] = oof
        print(f"[{name}] OOF AUC = {auc:.4f}")
    return oof_dict


def optimize_ensemble_weights(oof_dict, y):
    names = list(oof_dict.keys())
    oof_matrix = np.column_stack([oof_dict[n] for n in names])

    def neg_auc(w):
        w = np.clip(w, 0, None)
        w = w / (w.sum() + 1e-9)
        pred = oof_matrix @ w
        return -roc_auc_score(y, pred)

    n = len(names)
    res = minimize(neg_auc, x0=np.ones(n) / n, method="Nelder-Mead",
                    options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 2000})
    w = np.clip(res.x, 0, None)
    w = w / w.sum()

    print("\n최적 앙상블 가중치:")
    for name, wi in zip(names, w):
        print(f"  {name:20s}: {wi:.4f}")

    final_pred = oof_matrix @ w
    print(f"\n최종 앙상블 AUC = {roc_auc_score(y, final_pred):.4f}")

    # 단순 평균과도 비교
    simple_avg = oof_matrix.mean(axis=1)
    print(f"(참고) 단순 평균 앙상블 AUC = {roc_auc_score(y, simple_avg):.4f}")

    return dict(zip(names, w)), final_pred


def report_metrics(y, proba, threshold=0.5, label="Ensemble"):
    pred = (proba >= threshold).astype(int)
    print(f"\n[{label}] threshold={threshold}")
    print(f"  AUC={roc_auc_score(y, proba):.4f}  "
          f"Precision={precision_score(y, pred):.4f}  "
          f"Recall={recall_score(y, pred):.4f}  "
          f"F1={f1_score(y, pred):.4f}")
