"""0단계: 원본 CSV에서 분석용 표본(data/*_small.csv)을 만든다.

거래가 아니라 "고객"을 5% 뽑는다. 거래를 무작위로 뽑으면 한 고객의 구매 기록이
군데군데 빠져서 재구매나 과거 구매 기반 추천을 제대로 볼 수 없기 때문이다.
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"
MONTHS = 13
SAMPLE_RATE = 0.05
SEED = 42
CHUNK_ROWS = 2_000_000


def window_start(last_day):
    """이 날짜보다 뒤(초과)인 거래만 남긴다. YYYY-MM-DD 문자열은 그대로 비교해도 날짜 순서와 같다."""
    return (pd.Timestamp(last_day) - pd.DateOffset(months=MONTHS)).strftime("%Y-%m-%d")


def read_recent_transactions():
    last, kept, total = "", [], 0
    reader = pd.read_csv(
        DATA / "transactions_train.csv",
        # article_id를 숫자로 읽으면 맨 앞의 0이 사라진다
        dtype={"t_dat": str, "customer_id": str, "article_id": str},
        chunksize=CHUNK_ROWS,
    )
    for chunk in reader:
        total += len(chunk)
        last = max(last, chunk["t_dat"].max())
        # last는 커지기만 하므로, 여기서 버린 행은 최종 기준으로도 범위 밖이다
        kept.append(chunk[chunk["t_dat"] > window_start(last)])
    tx = pd.concat(kept, ignore_index=True)
    tx = tx[tx["t_dat"] > window_start(last)]
    print(f"원본 거래: {total:,}행, 마지막 거래일 {last}")
    print(f"최근 {MONTHS}개월({tx['t_dat'].min()} ~ {tx['t_dat'].max()}): {len(tx):,}행")
    return tx


def main():
    tx = read_recent_transactions()

    # 정렬한 뒤 뽑아야 파일의 행 순서와 상관없이 항상 같은 고객이 뽑힌다
    buyers = pd.Series(sorted(tx["customer_id"].unique()))
    chosen = set(buyers.sample(frac=SAMPLE_RATE, random_state=SEED))
    print(f"구매 고객: {len(buyers):,}명 -> 표본 {len(chosen):,}명")

    tx = tx[tx["customer_id"].isin(chosen)]
    customers = pd.read_csv(DATA / "customers.csv", dtype={"customer_id": str, "postal_code": str})
    customers = customers[customers["customer_id"].isin(chosen)]
    articles = pd.read_csv(DATA / "articles.csv", dtype={"article_id": str})
    articles = articles[articles["article_id"].isin(set(tx["article_id"]))]

    for name, df in [("transactions", tx), ("customers", customers), ("articles", articles)]:
        df.to_csv(DATA / f"{name}_small.csv", index=False)
        print(f"{name}_small.csv: {len(df):,}행")


if __name__ == "__main__":
    main()
