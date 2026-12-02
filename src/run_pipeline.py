"""전체 파이프라인: 피처 생성 → 후보 피처 선택(K) → 5개 모델 튜닝 → OOF 앙상블 → Task 2 선택 전략 비교.

사용법:
    python src/run_pipeline.py --train data/train.csv [--extra data/processed_tire_data_comprehensive.csv]
                               [--gru data/train_final_v8.csv] [--k 20] [--trials 40]
"""
import argparse
import json
from pathlib import Path

import pandas as pd

import features as F
import selection as S
import train_ensemble as T
from decision import compare_strategies


def build_candidate_pool(df, curves, baseline_cols, extra_path=None, gru_path=None):
    blocks = [F.aspect_normalized_scale(df), F.cross_curve_features(df), F.build_vibration_block(curves)]
    if extra_path and Path(extra_path).exists():
        blocks.append(F.load_reusable_comprehensive_features(extra_path, baseline_cols))
    if gru_path and Path(gru_path).exists():
        blocks.append(F.load_gru_embeddings(gru_path, len(df)))
    return pd.concat([b.reset_index(drop=True) for b in blocks], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--extra", default=None, help="사전 계산된 열·경화 피처 CSV (선택)")
    ap.add_argument("--gru", default=None, help="GRU 곡선 임베딩 CSV (선택)")
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    T.N_TRIALS = args.trials
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.train)
    y = (df["Class"] == "NG").astype(int)

    X_base, curves = F.build_baseline_matrix(df, y)
    pool = build_candidate_pool(df, curves, X_base.columns, args.extra, args.gru)
    print(f"baseline {X_base.shape[1]}개 + 후보 {pool.shape[1]}개")

    ranked = S.rank_candidates(X_base, pool, y, T.USE_GPU)
    X = pd.concat([X_base.reset_index(drop=True), pool[ranked[:args.k]].reset_index(drop=True)], axis=1)
    S.repeated_paired_check(X_base, X, y, "XGBoost", T.USE_GPU, n_repeats=5)

    best = {"lgbm": T.tune_lgbm(X, y), "xgb": T.tune_xgb(X, y), "catboost": T.tune_catboost(X, y),
            "rf": T.tune_rf(X, y), "logreg": T.tune_logreg(X, y)}
    oof = T.get_all_oof(T.build_model_factories(best), X, y)
    weights, final = T.optimize_ensemble_weights(oof, y)
    T.report_metrics(y, final, threshold=0.5, label="Ensemble (thr=0.5)")
    T.report_metrics(y, final, threshold=0.3, label="Ensemble (thr=0.3)")

    print("\n[Task 2] OOF 확률 기준 선택 전략 비교")
    print(compare_strategies(y.values, final).to_string(index=False))

    json.dump({"best_params": best, "weights": weights, "features": list(X.columns)},
              open(out / "run_summary.json", "w"), ensure_ascii=False, indent=2, default=str)
    pd.DataFrame({"oof_ensemble": final, "y": y}).to_csv(out / "oof_predictions.csv", index=False)


if __name__ == "__main__":
    main()
