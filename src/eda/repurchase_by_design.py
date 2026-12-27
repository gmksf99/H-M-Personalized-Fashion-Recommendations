"""4단계 준비: 재구매율을 상품(article_id)과 디자인(product_code) 기준으로 비교한다.

article_id는 색상까지 구분하므로, 같은 티셔츠를 다른 색으로 산 것은 상품 기준 재구매에 안 잡힌다.
최종 평가 주는 보지 않는다.
"""
import pandas as pd

from src.prepare.data import load_transactions, split


def repeat_rate(tx, item):
    """같은 고객이 같은 item을 다른 날 다시 산 고객-item 쌍의 비율."""
    days = tx.drop_duplicates(["customer_id", item, "t_dat"]).groupby(["customer_id", item]).size()
    return len(days), int((days >= 2).sum())


def main():
    train, valid, _ = split(load_transactions())
    tx = pd.concat([train, valid])
    for df in (tx, train, valid):
        df["product_code"] = df["article_id"].str[:7]  # articles의 product_code와 같음을 확인했다

    for item, label in [("article_id", "상품"), ("product_code", "디자인")]:
        pairs, repeated = repeat_rate(tx, item)
        print(f"{label} 기준: 고객-{label} {pairs:,}쌍 중 재구매 {repeated:,}쌍 ({repeated / pairs:.1%})")

    truth = valid[["customer_id", "article_id", "product_code"]].drop_duplicates()
    same_item = truth.merge(train[["customer_id", "article_id"]].drop_duplicates(), how="left", indicator=True)["_merge"].eq("both")
    same_design = truth.merge(train[["customer_id", "product_code"]].drop_duplicates(), how="left", indicator=True)["_merge"].eq("both")
    print(f"\n검증 주 정답 {len(truth):,}쌍 중")
    print(f"  전에 산 상품 그대로: {same_item.sum():,}쌍 ({same_item.mean():.1%})")
    new_color = same_design & ~same_item
    print(f"  전에 산 디자인의 다른 색상: {new_color.sum():,}쌍 ({new_color.mean():.1%})")


if __name__ == "__main__":
    main()
