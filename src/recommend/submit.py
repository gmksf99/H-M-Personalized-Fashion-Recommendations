"""7단계: 최종 모델. 전체 구매 고객의 30%로 학습해 전체 고객 1,371,980명의 추천을 만든다. 먼저 full_data.py를 실행해야 한다.

python -m src.recommend.submit valid   검증 주에서 확인 (평가는 표본 고객이라 4단계와 비교할 수 있다)
python -m src.recommend.submit train   마지막 6주로 최종 모델을 학습해 저장한다 (제출 파일과 웹 화면이 함께 쓴다)
python -m src.recommend.submit write   저장한 모델로 다음 7일을 예측해 원본 데이터/submission_link.csv에 쓴다
"""
import sys
import time
from multiprocessing import Pool

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.recommend.baseline import K, score
from src.recommend.candidates import DATA, candidates_for, link_stats, shared_stats
from src.prepare.full_data import LAST_DAY, load_full
from src.recommend.ranker import TRAIN_WEEKS, TREES, fit, recall, show, to_sets, top12

SAMPLE = DATA.parent / "원본 데이터" / "sample_submission.csv"
SUBMISSION = SAMPLE.with_name("submission_link.csv")
MODELS = [DATA / f"final_model_{i}.txt" for i in (1, 2, 3)]
# 시드 하나의 운에 덜 좌우되도록 모델 3개의 점수를 평균한다
SEEDS = [{}, *({"bagging_seed": 100 + i, "feature_fraction_seed": 200 + i, "extra_seed": 300 + i} for i in (1, 2))]
END = (pd.Timestamp(LAST_DAY) - pd.Timestamp("2019-01-01")).days + 1  # 마지막 거래일 다음 날
TRAIN_SHARE = 0.3  # 30%부터는 100%까지 늘려도 검증 점수가 거의 같았다
MAX_PAIRS = 30  # 전체 고객이면 함께 산 쌍이 너무 많아서 상품마다 점수가 높은 30개만 쓴다
WORKERS, CHUNK = 4, 10_000

shared = {}


def sample_customers(customers):
    """0단계에서 뽑은 5% 표본 고객의 번호."""
    sample = pd.read_csv(DATA / "customers_small.csv", usecols=["customer_id"], dtype=str)["customer_id"]
    return pd.Index(customers["customer_id"]).get_indexer(sample)


def training_customers(tx, customers):
    """학습 고객: 5% 표본에 다른 구매 고객을 무작위로 더해 전체 구매 고객의 30%를 맞춘다."""
    sample, everyone = sample_customers(customers), np.unique(tx["c"])
    others = np.setdiff1d(everyone, sample)
    more = np.random.default_rng(42).choice(others, int(len(everyone) * TRAIN_SHARE) - len(sample), replace=False)
    return np.concatenate([sample, more])


def full_stats(hist, cutoff, art, customers):
    """최종 모델이 쓰는 통계: 기본 통계와 함께 많이 팔린 상품 점수."""
    stats = shared_stats(hist, cutoff, art, customers, MAX_PAIRS)
    stats["links"] = link_stats(hist, cutoff, art)
    return stats


def make_week(tx, start, art, customers, buyers, positive_only):
    """start일부터 7일 동안 산 buyers의 후보, 피처, 정답. 메모리를 아끼려고 고객을 나눠 만든다."""
    target = tx[(tx["day"] >= start) & (tx["day"] < start + 7) & tx["c"].isin(buyers)]
    truth = target[["c", "a"]].drop_duplicates()
    targets = np.sort(truth["c"].unique())
    hist = tx[tx["day"] < start]
    stats = full_stats(hist, start, art, customers)
    hist = hist[hist["c"].isin(targets)]
    parts = []
    for i in range(0, len(targets), CHUNK):
        group = targets[i:i + CHUNK]
        cand, _ = candidates_for(hist[hist["c"].isin(group)], stats, start, group, art, customers, recent=True)
        cand = cand.merge(truth.assign(label=1), on=["c", "a"], how="left")
        cand["label"] = cand["label"].fillna(0).astype(int)
        if positive_only:  # 정답이 없는 묶음은 순위를 배울 수 없다
            cand = cand[cand.groupby("c")["label"].transform("max") == 1]
        parts.append(cand.astype({c: "float32" for c in cand.select_dtypes("float64")}))
    return pd.concat(parts, ignore_index=True), truth


def start_trainer(start):
    tx, art, customers = load_full()
    buyers = training_customers(tx, customers)
    shared["train"] = tx[tx["day"] < start], start, art, customers, buyers


def train_week(i):
    past, start, art, customers, buyers = shared["train"]
    cand, _ = make_week(past, start - 7 * i, art, customers, buyers, positive_only=True)
    print(f"  학습 자료: {i}주 전", flush=True)
    return cand.assign(week=i)


def train(start):
    """start 직전 6주를 각각 맞힐 주로 삼아 200그루짜리 모델 3개를 학습한다. 메모리 때문에 2주씩 처리한다."""
    with Pool(2, start_trainer, (start,)) as pool:
        parts = pool.map(train_week, range(TRAIN_WEEKS, 0, -1), chunksize=1)
    data = pd.concat(parts, ignore_index=True)
    return [fit(data, TRAIN_WEEKS, TREES, **seeds).booster_ for seeds in SEEDS]


def load_models():
    return [lgb.Booster(model_str=path.read_text(encoding="utf-8")) for path in MODELS]


def predict(models, cand):
    return np.mean([m.predict(cand[m.feature_name()], num_threads=2) for m in models], axis=0)


def start_worker(*args):
    shared["args"] = args


def predict_chunk(job):
    targets, own = job
    models, stats, start, art, customers = shared["args"]
    cand, _ = candidates_for(own, stats, start, targets, art, customers, recent=True)
    return top12(cand, predict(models, cand))


def predict_all(models, tx, start, art, customers):
    """고객 번호 -> 추천 12개. 구매 기록이 없는 고객은 나이만 다르므로 나이마다 한 번만 계산한다."""
    stats = full_stats(tx, start, art, customers)
    known = np.sort(tx["c"].unique())
    new = customers.drop(index=known)
    age = new["age"].fillna(-1)
    first = age.drop_duplicates()
    targets = np.sort(np.concatenate([known, first.index.to_numpy()]))

    tx = tx.sort_values("c", kind="stable", ignore_index=True)
    chunks = [targets[i:i + CHUNK] for i in range(0, len(targets), CHUNK)]
    c = tx["c"].to_numpy()
    jobs = ((t, tx.iloc[np.searchsorted(c, t[0]):np.searchsorted(c, t[-1], "right")]) for t in chunks)
    recs = {}
    with Pool(WORKERS, start_worker, (models, stats, start, art, customers)) as pool:
        for n, part in enumerate(pool.imap(predict_chunk, jobs), 1):
            recs.update(part)
            if n % 10 == 0:
                print(f"  예측 {n}/{len(chunks)}", flush=True)
    same_age = dict(zip(first, first.index))
    recs.update({i: recs[same_age[a]] for i, a in age.items()})
    return recs


def write(recs, art, customers):
    """샘플 파일의 고객 순서 그대로 채운다. 다 쓴 뒤에 바꿔치기해서 중간에 멈춰도 파일이 깨지지 않는다."""
    ids = art["article_id"].to_numpy()
    order = pd.read_csv(SAMPLE, usecols=["customer_id"], dtype=str)["customer_id"]
    rows = pd.Index(customers["customer_id"]).get_indexer(order)
    assert (rows >= 0).all()
    out = pd.DataFrame({"customer_id": order, "prediction": [" ".join(ids[recs[r]]) for r in rows]})
    temp = SUBMISSION.with_suffix(".tmp")
    out.to_csv(temp, index=False, lineterminator="\n")
    temp.replace(SUBMISSION)
    print(f"{SUBMISSION}: 고객 {len(out):,}명")


def main(mode):
    clock = time.time()
    if mode == "train":
        # LightGBM이 한글 경로에 저장하지 못할 수 있어 문자열로 받아 쓴다
        for path, model in zip(MODELS, train(END), strict=True):
            path.write_text(model.model_to_string(), encoding="utf-8")
            print(f"{path.name} 저장")
    elif mode == "valid":
        start = END - 14
        models = train(start)  # 메모리를 아끼려고 학습이 끝난 뒤에 거래를 읽는다
        tx, art, customers = load_full()
        tx = tx[tx["day"] < END - 7]  # 최종 평가 주는 여기서 버린다
        cand, truth = make_week(tx, start, art, customers, sample_customers(customers), positive_only=False)
        print(f"평가 고객 {truth['c'].nunique():,}명, 후보 Recall {recall(cand, truth):.4f}")
        show("최종 모델 설정", score(top12(cand, predict(models, cand)), to_sets(truth)))
    else:
        tx, art, customers = load_full()
        recs = predict_all(load_models(), tx, END, art, customers)
        assert len(recs) == len(customers) and all(len(set(r)) == K for r in recs.values())
        write(recs, art, customers)
    print(f"{time.time() - clock:.0f}초")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("valid", "train", "write"):
        sys.exit(__doc__)
    main(sys.argv[1])
