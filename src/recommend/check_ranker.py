"""4단계 점검 (검증 주까지만 사용).

1. 누수 검사: 맞힐 주의 거래 내용을 뒤섞어도 후보와 피처가 그대로인지 확인한다.
2. 다른 색상 후보의 효과: 넣은 모델과 뺀 모델을 각각 학습해 MAP@12를 비교한다.
"""
import numpy as np
import pandas as pd

from src.recommend.candidates import build, load
from src.recommend.ranker import TRAIN_WEEKS, TREES, baselines, difference, features_of, fit, score, show, to_sets, top12


def check_leakage(tx, start, art, customers):
    original, _, _ = build(tx, start, art, customers)
    changed = tx.copy()
    future = changed["day"] >= start
    changed.loc[future, "price"] = 9.9
    changed.loc[future, "a"] = np.random.default_rng(0).permutation(changed.loc[future, "a"].to_numpy())
    changed["d"] = art["d"].to_numpy()[changed["a"]]
    after, _, _ = build(changed, start, art, customers)
    pd.testing.assert_frame_equal(original.drop(columns="label"), after.drop(columns="label"))
    print("누수 검사 통과: 맞힐 주의 거래를 바꿔도 후보와 피처가 같다")


def main():
    tx, art, customers = load()
    test_start = tx["day"].max() - 6
    tx = tx[tx["day"] < test_start]
    start = test_start - 7
    check_leakage(tx, start, art, customers)

    scores = {}
    for use_color, label in [(True, "다른 색상 포함"), (False, "다른 색상 제외")]:
        parts = []
        for i in range(TRAIN_WEEKS, 0, -1):
            c, _, _ = build(tx[tx["day"] < start], start - 7 * i, art, customers, use_color)
            parts.append(c[c.groupby("c")["label"].transform("max") == 1].assign(week=i))
        model = fit(pd.concat(parts, ignore_index=True), TRAIN_WEEKS, TREES)
        cand, truth, _ = build(tx, start, art, customers, use_color)
        actual = to_sets(truth)
        scores[use_color] = score(top12(cand, model.predict(features_of(cand, model))), actual)
        show(label, scores[use_color])
    print("다른 색상의 효과 MAP@12", difference(scores[True], scores[False]))
    strong = score(baselines(tx, start, truth, art)["(b) 과거 구매+인기 최근 1주"], actual)
    print("강한 기준 모델 대비 MAP@12", difference(scores[True], strong))


if __name__ == "__main__":
    main()
