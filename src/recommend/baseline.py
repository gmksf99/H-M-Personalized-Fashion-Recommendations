"""3단계: 기준 모델 2개를 비교한다.

python -m src.recommend.baseline          검증 주에서 학습 기간 3·6·13개월 비교
python -m src.recommend.baseline --final  위에서 가장 좋은 기간으로 최종 평가 주를 채점 (한 번만 실행)
"""
import sys

import pandas as pd

from src.prepare.data import last_months, load_transactions, split

K = 12
MONTHS = (3, 6, 13)
MODELS = {"popular": "(a) 인기상품", "history": "(b) 과거 구매+인기"}


def popular_items(history):
    """가장 많은 고객이 산 상품 K개. 한 명이 여러 개 사도 1명으로 센다. 동점이면 article_id 순."""
    buyers = history.groupby("article_id")["customer_id"].nunique().reset_index(name="n")
    return buyers.sort_values(["n", "article_id"], ascending=[False, True])["article_id"].head(K).tolist()


def past_items(history, customers):
    """고객별 과거 구매상품을 최근에 산 순서로. 같은 날이면 여러 번 산 상품 먼저, 그다음 article_id 순."""
    own = history[history["customer_id"].isin(customers)]
    own = own.groupby(["customer_id", "article_id"])["t_dat"].agg(["max", "size"]).reset_index()
    own = own.sort_values(["customer_id", "max", "size", "article_id"], ascending=[True, False, False, True])
    return own.groupby("customer_id")["article_id"].agg(list).to_dict()


def recommend(history, customers):
    """모델별 {고객: 추천 12개}. 과거 기록이 없는 고객은 두 모델 모두 인기상품을 받는다."""
    popular = popular_items(history)
    past = past_items(history, customers)
    filled = {}
    for c in customers:
        own = past.get(c, [])[:K]
        filled[c] = (own + [a for a in popular if a not in own])[:K]
    return {"popular": {c: popular for c in customers}, "history": filled}, set(past)


def score(recs, truth):
    """고객별 AP@12와 Recall@12. 이 값의 고객 평균이 MAP@12, Recall@12다."""
    rows = {}
    for c, actual in truth.items():
        hits, precision_sum = 0, 0.0
        for rank, item in enumerate(recs[c], start=1):
            if item in actual:
                hits += 1
                precision_sum += hits / rank
        rows[c] = (precision_sum / min(len(actual), K), hits / len(actual))
    return pd.DataFrame.from_dict(rows, orient="index", columns=["MAP@12", "Recall@12"])


def evaluate(past_tx, target, months):
    """past_tx의 마지막 N개월로 추천을 만들고 target 주의 실제 구매로 채점한다."""
    start = target["t_dat"].min()
    history = last_months(past_tx, start, months)
    assert history["t_dat"].max() < start, "미래 정보가 섞임"
    truth = target.groupby("customer_id")["article_id"].agg(set).to_dict()
    recs, known = recommend(history, list(truth))
    return {m: score(r, truth) for m, r in recs.items()}, known


def main():
    train, valid, test = split(load_transactions())

    print(f"== 검증 주: 평가 고객 {valid['customer_id'].nunique():,}명")
    results = []
    for months in MONTHS:
        scores, known = evaluate(train, valid, months)
        for model, s in scores.items():
            results.append({"model": model, "months": months, **s.mean()})
            print(f"{months:>2}개월 {MODELS[model]}: MAP@12 {s['MAP@12'].mean():.5f}, Recall@12 {s['Recall@12'].mean():.5f}")
    best = max(results, key=lambda r: r["MAP@12"])
    print(f"검증 MAP@12 1위: {best['months']}개월 {MODELS[best['model']]}")

    if "--final" not in sys.argv:
        return

    # 최종 평가 시점에는 검증 주도 이미 지난 기록이므로 학습에 넣는다
    past_tx = pd.concat([train, valid])
    scores, known = evaluate(past_tx, test, best["months"])
    warm = scores["popular"].index.isin(known)
    print(f"\n== 최종 평가 주: 학습 {best['months']}개월, 평가 고객 {len(warm):,}명, "
          f"이전 기록 없음 {(~warm).sum():,}명 ({(~warm).mean():.1%})")
    for model, s in scores.items():
        print(f"{MODELS[model]}: MAP@12 {s['MAP@12'].mean():.5f}, Recall@12 {s['Recall@12'].mean():.5f}, "
              f"1개 이상 맞힌 고객 {(s['Recall@12'] > 0).mean():.1%}")
        for label, part in [("기록 있음", s[warm]), ("기록 없음", s[~warm])]:
            print(f"    {label}: MAP@12 {part['MAP@12'].mean():.5f}, Recall@12 {part['Recall@12'].mean():.5f}")


if __name__ == "__main__":
    main()
