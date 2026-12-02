"""대회 데이터와 같은 컬럼 구조의 무작위 데이터를 만든다 (파이프라인 동작 확인용)."""
import numpy as np
import pandas as pd


def make_dummy(n=120, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 256)
    aspect = rng.choice([40, 45, 50, 55, 60, 65], n).astype(float)
    data = {}
    for i in range(256):
        data[f"x{i}"] = t[i] * aspect / 50 + rng.normal(0, .02, n)
        data[f"y{i}"] = np.sin(np.pi * t[i]) * aspect / 50 + rng.normal(0, .02, n)
        data[f"p{i}"] = t[i] ** 2 + rng.normal(0, .02, n)
    df = pd.DataFrame(data)
    for i in range(1, 6):
        df[f"X{i}"] = i / 5 + rng.normal(0, .01, n)
        df[f"Y{i}"] = np.sin(np.pi * i / 5) + rng.normal(0, .05, n)
    for j in range(1, 5):
        df[f"G{j}"] = rng.normal(0, 1, n)
    df["Width"] = rng.choice([205, 225, 245], n)
    df["Aspect"] = aspect
    df["Inch"] = rng.choice([16, 17, 18], n)
    for k in range(1, 12):
        df[f"Proc_Param{k}"] = rng.normal(0, 1, n) if k != 6 else rng.integers(0, 3, n)
    df["Mass_Pilot"] = rng.integers(0, 2, n)
    df["Plant"] = rng.choice(["A", "B", "C"], n)
    df["Class"] = np.where(rng.random(n) < 0.15, "NG", "OK")
    return df
