"""6단계 준비: 표본 고객 전원의 추천 12개를 7단계 최종 모델로 미리 계산해 저장한다. submit.py train을 먼저 실행해야 한다.

마지막 거래일 다음 7일을 예측한다. 평가가 끝난 뒤의 실제 사용 단계이므로 모든 거래를 학습에 쓴다.
"""
import numpy as np
import pandas as pd

from src.recommend.baseline import K
from src.recommend.candidates import candidates_for, shared_stats
from src.prepare.data import DATA
from src.prepare.full_data import load_full
from src.recommend.ranker import top12
from src.recommend.submit import END, MAX_PAIRS, load_model, predict, sample_customers

PATH = DATA / "recommendations_small.csv"
CHUNK = 5_000
# 추천 이유로 보여줄 말: 상품이 후보에 들어온 경로. 여러 경로에 해당하면 앞의 것을 쓴다.
# LightGBM이 그 순위를 매긴 이유는 아니다
REASONS = {
    "past": "전에 산 상품", "color": "산 디자인의 다른 색상", "co": "산 상품과 함께 팔린 상품",
    "age": "같은 나이대에서 인기", "pop": "최근 1주 인기",
}


def routes(sources):
    """(고객, 상품) -> 후보에 들어온 경로"""
    table = pd.concat([sources[key][["c", "a"]].assign(route=key) for key in REASONS])
    return table.drop_duplicates(["c", "a"]).set_index(["c", "a"])["route"]


def main():
    tx, art, customers = load_full()
    model = load_model()
    stats = shared_stats(tx, END, art, customers, MAX_PAIRS)
    sample = np.sort(sample_customers(customers))
    tx = tx[tx["c"].isin(sample)]
    recs, reasons = {}, {}
    for i in range(0, len(sample), CHUNK):
        targets = sample[i:i + CHUNK]
        cand, sources = candidates_for(tx[tx["c"].isin(targets)], stats, END, targets, art, customers, recent=True)
        part = top12(cand, predict(model, cand))
        route = routes(sources)
        for c, picked in part.items():
            reasons[c] = route.loc[[(c, a) for a in picked]].tolist()
        recs.update(part)
    assert len(recs) == len(sample) and all(len(set(r)) == K for r in recs.values())
    assert all(len(r) == K for r in reasons.values())
    ids = art["article_id"].to_numpy()
    pd.DataFrame({
        "customer_id": customers["customer_id"].to_numpy()[sample],
        "article_ids": [" ".join(ids[recs[c]]) for c in sample],
        "reasons": [" ".join(reasons[c]) for c in sample],
    }).to_csv(PATH, index=False)
    print(f"{PATH.name}: 고객 {len(recs):,}명, 고객당 {K}개")


if __name__ == "__main__":
    main()
