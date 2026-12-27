"""1단계: 분할 결과와 검증 주의 평가 대상 고객을 확인한다.

최종 평가 주는 날짜 범위만 출력하고, 구매 내용이나 고객 수는 보지 않는다.
"""
from src.prepare.data import last_months, load_transactions, split


def main():
    train, valid, test = split(load_transactions())
    for name, df in [("학습", train), ("검증", valid)]:
        print(
            f"{name}: {df['t_dat'].min():%Y-%m-%d} ~ {df['t_dat'].max():%Y-%m-%d}, "
            f"거래 {len(df):,}행, 고객 {df['customer_id'].nunique():,}명"
        )
    print(f"최종 평가: {test['t_dat'].min():%Y-%m-%d} ~ {test['t_dat'].max():%Y-%m-%d}")

    # 평가 대상 = 그 주에 실제로 구매한 고객 (정답이 없는 고객은 점수를 매길 수 없다)
    targets = set(valid["customer_id"])
    pairs = valid.drop_duplicates(["customer_id", "article_id"])
    print(f"\n검증 평가 대상 고객: {len(targets):,}명, 고객당 정답 상품 평균 {len(pairs) / len(targets):.2f}개")

    valid_start = valid["t_dat"].min()
    for months in (3, 6, 13):
        history = last_months(train, valid_start, months)
        cold = len(targets - set(history["customer_id"]))
        print(
            f"학습 {months}개월({history['t_dat'].min():%Y-%m-%d}~): 거래 {len(history):,}행, "
            f"이전 기록 없는 평가 고객 {cold:,}명 ({cold / len(targets):.1%})"
        )

    new_items = set(valid["article_id"]) - set(train["article_id"])
    print(f"검증 주 상품 {valid['article_id'].nunique():,}개 중 학습 기간에 없던 상품 {len(new_items):,}개")
    hit = pairs["article_id"].isin(new_items).mean()
    print(f"정답(고객-상품 쌍) 중 학습 기간에 없던 상품의 비율 {hit:.1%}")


if __name__ == "__main__":
    main()
