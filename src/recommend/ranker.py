"""4단계: LightGBM 순위 모델.

python -m src.recommend.ranker recall   검증 주에서 후보 Recall 비교 (다른 색상 넣기 전후)
python -m src.recommend.ranker valid    검증 주에서 설정 비교
python -m src.recommend.ranker final    고정한 설정으로 최종 평가 주를 채점 (한 번만 실행)
"""
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.recommend.baseline import K, score
from src.recommend.candidates import ATTRIBUTES, build, load

# 검증 주에서 고른 설정
TRAIN_WEEKS, TREES = 6, 200


def recall(cand, truth):
    """정답 중 후보에 든 비율을 고객별로 구해 평균한다 (Recall@12와 같은 방식)."""
    hit = truth.merge(cand[["c", "a"]].drop_duplicates(), on=["c", "a"], how="left", indicator=True)
    return (hit["_merge"] == "both").groupby(hit["c"]).mean().mean()


def train_model(tx, start, art, customers, weeks, trees):
    """start 직전 weeks개의 주를 각각 '맞힐 주'로 삼아 학습한다. start 이후 정보는 쓰지 않는다."""
    past = tx[tx["day"] < start]
    parts = []
    for i in range(weeks, 0, -1):
        cand, _, _ = build(past, start - 7 * i, art, customers)
        cand = cand[cand.groupby("c")["label"].transform("max") == 1]  # 정답이 없는 묶음은 순위를 배울 수 없다
        parts.append(cand.assign(week=i))
    data = pd.concat(parts, ignore_index=True)
    return fit(data, weeks, trees)


def fit(data, weeks, trees, **seeds):
    data = data[data["week"] <= weeks]
    model = lgb.LGBMRanker(
        objective="lambdarank", n_estimators=trees, learning_rate=0.05, num_leaves=31, min_child_samples=100,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, n_jobs=6,
        deterministic=True, force_row_wise=True, verbose=-1, **seeds,
    )
    x = data.drop(columns=["c", "a", "label", "week"])
    group = data.groupby(["week", "c"], sort=False).size().to_numpy()
    return model.fit(x, data["label"], group=group, categorical_feature=ATTRIBUTES)


def top12(cand, points):
    ranked = cand[["c", "a"]].assign(p=points).sort_values(["c", "p", "a"], ascending=[True, False, True])
    return ranked[ranked.groupby("c").cumcount() < K].groupby("c")["a"].agg(list).to_dict()


def features_of(cand, model):
    return cand[model.feature_name_]


def baselines(tx, start, truth, art):
    """3단계 기준 모델과, 인기상품을 최근 1주로 바꾼 더 강한 기준 모델."""
    hist = tx[tx["day"] < start]
    targets = truth["c"].unique()
    own = hist[hist["c"].isin(targets)].groupby(["c", "a"])["day"].agg(["max", "size"]).reset_index()
    own = own.merge(art["article_id"].rename("id"), left_on="a", right_index=True)
    own = own.sort_values(["c", "max", "size", "id"], ascending=[True, False, False, True]).groupby("c")["a"].agg(list)
    out = {}
    for label, h in [("13개월", hist), ("최근 1주", hist[hist["day"] >= start - 7])]:
        n = h.groupby("a")["c"].nunique().reset_index(name="n").merge(art["article_id"].rename("id"), left_on="a", right_index=True)
        pop = n.sort_values(["n", "id"], ascending=[False, True])["a"].head(K).tolist()
        out[f"(a) 인기상품 {label}"] = {c: pop for c in targets}
        out[f"(b) 과거 구매+인기 {label}"] = {
            c: (own.get(c, [])[:K] + [a for a in pop if a not in own.get(c, [])[:K]])[:K] for c in targets}
    return out


def to_sets(truth):
    return truth.groupby("c")["a"].agg(set).to_dict()


def show(name, s):
    print(f"{name}: MAP@12 {s['MAP@12'].mean():.5f}, Recall@12 {s['Recall@12'].mean():.5f}, "
          f"1개 이상 맞힌 고객 {(s['Recall@12'] > 0).mean():.1%}")


def difference(a, b, rounds=2000):
    """두 모델의 MAP@12 차이와 95% 구간. 평가 고객을 다시 뽑아(부트스트랩) 우연의 크기를 본다."""
    d = (a["MAP@12"] - b["MAP@12"]).to_numpy()
    rng = np.random.default_rng(42)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(rounds)]
    low, high = np.percentile(boot, [2.5, 97.5])
    return f"{d.mean():+.5f} (95% 구간 {low:+.5f} ~ {high:+.5f})"


def run_recall(tx, start, art, customers):
    with_color, truth, sources = build(tx, start, art, customers, use_color=True, features=False)
    without, _, _ = build(tx, start, art, customers, use_color=False, features=False)
    print(f"평가 고객 {truth['c'].nunique():,}명, 정답 {len(truth):,}쌍")
    names = {"past": "과거 구매", "co": "함께 산 상품", "color": "다른 색상", "age": "나이대별 인기", "pop": "최근 1주 인기 100"}
    for key, label in names.items():
        s = sources[key][sources[key]["rank"] <= 100]
        print(f"  {label}: 고객당 평균 {len(s) / truth['c'].nunique():.1f}개, Recall {recall(s, truth):.4f}")
    for label, c in [("다른 색상 넣기 전", without), ("다른 색상 넣은 후", with_color)]:
        per = c.groupby("c").size()
        print(f"{label}: 고객당 {per.min()}~{per.max()}개, 후보 Recall {recall(c, truth):.4f}, 맞힌 정답 {c['label'].sum():,}쌍")


def main(mode):
    tx, art, customers = load()
    test_start = tx["day"].max() - 6
    valid_start = test_start - 7

    if mode == "final":
        start = test_start
    else:
        start = valid_start
        tx = tx[tx["day"] < test_start]  # 최종 평가 주는 여기서 버린다

    if mode == "recall":
        return run_recall(tx, start, art, customers)

    cand, truth, _ = build(tx, start, art, customers)
    actual = to_sets(truth)
    print(f"평가 고객 {len(actual):,}명, 후보 Recall {recall(cand, truth):.4f}")
    base = {name: score(recs, actual) for name, recs in baselines(tx, start, truth, art).items()}
    for name, s in base.items():
        show(name, s)

    if mode == "valid":
        past = tx[tx["day"] < start]
        parts = []
        for i in range(8, 0, -1):
            c, _, _ = build(past, start - 7 * i, art, customers)
            parts.append(c[c.groupby("c")["label"].transform("max") == 1].assign(week=i))
        data = pd.concat(parts, ignore_index=True)
        print(f"학습 자료(최대 8주): {len(data):,}행")
        for weeks in (2, 4, 6, 8):
            model = fit(data, weeks, 400)
            for trees in (50, 100, 200, 400):
                points = model.predict(features_of(cand, model), num_iteration=trees)
                show(f"LightGBM {weeks}주 {trees}그루", score(top12(cand, points), actual))
        return

    model = train_model(tx, start, art, customers, TRAIN_WEEKS, TREES)
    s = score(top12(cand, model.predict(features_of(cand, model))), actual)
    show(f"LightGBM {TRAIN_WEEKS}주 {TREES}그루", s)
    for name in base:
        if name.startswith("(b)"):
            print(f"  {name} 대비 MAP@12 {difference(s, base[name])}")
    known = s.index.isin(tx.loc[tx["day"] < start, "c"].unique())
    print(f"기록 있음 {known.sum():,}명 MAP@12 {s[known]['MAP@12'].mean():.5f}, "
          f"기록 없음 {(~known).sum():,}명 MAP@12 {s[~known]['MAP@12'].mean():.5f}")
    gain = pd.Series(model.booster_.feature_importance("gain"), model.feature_name_).sort_values(ascending=False)
    print("중요한 피처(gain %):", (gain / gain.sum() * 100).head(10).round(1).to_dict())


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("recall", "valid", "final"):
        sys.exit(__doc__)
    main(sys.argv[1])
