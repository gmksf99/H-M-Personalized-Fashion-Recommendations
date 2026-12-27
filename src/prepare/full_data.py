"""제출용: 원본 거래의 최근 13개월을 전체 고객 기준 정수 번호로 바꿔 저장하고 읽는다.

python -m src.prepare.full_data   data/full_tx.npz 를 만든다 (한 번만 실행)
"""
import numpy as np
import pandas as pd

from src.recommend.candidates import AGE_BINS, ITEM_COLUMNS
from src.prepare.data import DATA
from src.prepare.make_sample import CHUNK_ROWS, window_start

CACHE = DATA / "full_tx.npz"
LAST_DAY = "2020-09-22"


def load_tables():
    """전체 상품과 고객. candidates.load()와 같은 모양이고 행 번호가 a, c가 된다."""
    articles = pd.read_csv(DATA / "articles.csv", dtype={"article_id": str, "product_code": str})
    art = articles[["article_id"] + ITEM_COLUMNS].copy()
    art["d"] = pd.factorize(articles["product_code"])[0]
    customers = pd.read_csv(DATA / "customers.csv", dtype={"customer_id": str}, usecols=["customer_id", "age"])
    customers["age_bin"] = pd.cut(customers["age"], AGE_BINS, right=False, labels=False).fillna(-1).astype(int)
    return art, customers


def make_cache():
    art, customers = load_tables()
    items, people = pd.Index(art["article_id"]), pd.Index(customers["customer_id"])
    first, last, parts = window_start(LAST_DAY), "", []
    reader = pd.read_csv(DATA / "transactions_train.csv", chunksize=CHUNK_ROWS,
                         dtype={"t_dat": str, "customer_id": str, "article_id": str})
    for chunk in reader:
        last = max(last, chunk["t_dat"].max())
        chunk = chunk[chunk["t_dat"] > first]
        if chunk.empty:
            continue
        day = (pd.to_datetime(chunk["t_dat"]) - pd.Timestamp("2019-01-01")).dt.days
        parts.append({
            "c": people.get_indexer(chunk["customer_id"]).astype("int32"),
            "a": items.get_indexer(chunk["article_id"]).astype("int32"),
            "day": day.to_numpy("int32"),
            "price": chunk["price"].to_numpy("float64"),
            "online": (chunk["sales_channel_id"] == 2).to_numpy("float32"),
        })
    assert last == LAST_DAY
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    assert (out["c"] >= 0).all() and (out["a"] >= 0).all()
    np.savez(CACHE, **out)
    print(f"{len(out['c']):,}행, 구매 고객 {len(np.unique(out['c'])):,}명")


def load_full():
    art, customers = load_tables()
    with np.load(CACHE) as z:
        tx = pd.DataFrame({k: z[k] for k in z.files})
    tx["d"] = art["d"].to_numpy("int32")[tx["a"]]
    tx["age_bin"] = customers["age_bin"].to_numpy("int32")[tx["c"]]
    return tx, art, customers


if __name__ == "__main__":
    make_cache()
