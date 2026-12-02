"""Task 2: 비용 구조를 반영한 생산 설계안 선택.

양품을 고르면 +100원, 불량을 고르면 -2,000원.
후보 i를 골랐을 때의 기대이익  E_i = 100·(1 - p_i) - 2000·p_i = 100 - 2100·p_i
→ p_i < 100/2100 ≈ 4.76% 인 후보만 기대이익이 양수다.
"200개를 다 채워야 한다"는 전제 대신, 기대이익이 양수인 후보만 최대 200개까지 고른다.
"""
import numpy as np
import pandas as pd

GAIN_GOOD = 100
LOSS_BAD = 2000
MAX_SELECT = 200


def expected_profit(p_defect, gain=GAIN_GOOD, loss=LOSS_BAD):
    p = np.asarray(p_defect, dtype=float)
    return gain * (1 - p) - loss * p


def break_even_prob(gain=GAIN_GOOD, loss=LOSS_BAD):
    return gain / (gain + loss)


def select_designs(ids, p_defect, max_select=MAX_SELECT, gain=GAIN_GOOD, loss=LOSS_BAD):
    """기대이익이 양수인 후보를 기대이익 순으로 최대 max_select개 선택한다."""
    df = pd.DataFrame({"id": ids, "p_defect": p_defect})
    df["expected_profit"] = expected_profit(df["p_defect"], gain, loss)
    chosen = (df[df["expected_profit"] > 0]
              .sort_values("expected_profit", ascending=False)
              .head(max_select))
    df["selected"] = df["id"].isin(chosen["id"]).astype(int)
    return df.sort_values("expected_profit", ascending=False).reset_index(drop=True)


def realized_profit(y_true, selected, gain=GAIN_GOOD, loss=LOSS_BAD):
    """실제 라벨(1=불량)이 있을 때 선택 결과의 이익."""
    y = np.asarray(y_true)[np.asarray(selected) == 1]
    return int(gain * (y == 0).sum() - loss * (y == 1).sum())


def compare_strategies(y_true, p_defect, max_select=MAX_SELECT):
    """OOF 확률로 '200개 모두 선택' 전략과 '기대이익 양수만 선택' 전략을 비교한다."""
    p = np.asarray(p_defect)
    order = np.argsort(p)
    fill_all = np.zeros(len(p), dtype=int)
    fill_all[order[:max_select]] = 1
    ev = select_designs(np.arange(len(p)), p, max_select).sort_values("id")["selected"].values
    return pd.DataFrame([
        {"strategy": f"확률 낮은 순 {max_select}개 모두 선택", "n_selected": int(fill_all.sum()),
         "profit": realized_profit(y_true, fill_all)},
        {"strategy": "기대이익 양수만 선택", "n_selected": int(ev.sum()),
         "profit": realized_profit(y_true, ev)},
    ])
