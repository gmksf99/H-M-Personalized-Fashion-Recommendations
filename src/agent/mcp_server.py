"""6단계: 상품 검색과 고객 추천을 MCP 도구로 제공하는 서버.

stdio 방식이라 표준 출력은 통신에 쓰인다. 이 파일에서 print를 쓰면 안 된다.
"""
from functools import lru_cache

import pandas as pd
from mcp.server.fastmcp import FastMCP

from src.prepare.data import DATA
from src.recommend.make_recommendations import PATH, REASONS
from src.search.rag import Gemini
from src.search.search import ProductSearch

mcp = FastMCP("hm-shop", log_level="WARNING")


# 무거운 자료는 처음 쓸 때 한 번만 읽는다
@lru_cache
def searcher():
    return ProductSearch(), Gemini()


@lru_cache
def tables():
    recs = pd.read_csv(PATH, dtype=str).set_index("customer_id")
    # 추천에는 표본 고객이 산 적 없는 상품도 나오므로 전체 상품에서 찾는다
    items = pd.read_csv(DATA / "articles.csv", dtype=str, keep_default_na=False).set_index("article_id")
    return recs, items


@mcp.tool()
def search_products(question: str) -> dict:
    """상품의 종류, 색상, 용도로 상품을 찾는다. 특정 고객과 상관없는 상품 질문에 쓴다.

    question: 찾는 상품을 설명하는 말 (예: "해변에서 입을 비키니")
    """
    search, gemini = searcher()
    query = gemini.translate(question)
    found = search.search(query, 5)
    return {"search_query": query, "products": found.drop(columns="score").to_dict("records")}


@mcp.tool()
def get_recommendations(customer_id: str) -> dict:
    """특정 고객이 다음 1주에 살 만한 상품 12개와 추천 이유(reason)를 순위대로 돌려준다. 고객 ID가 있을 때만 쓴다.

    customer_id: 64자리 고객 ID. 사용자가 준 값을 그대로 넣는다
    """
    recs, items = tables()
    if customer_id not in recs.index:
        return {"error": "이 고객 ID의 추천이 없습니다. ID를 확인해 주세요.", "products": []}
    row = recs.loc[customer_id]
    picked = zip(row["article_ids"].split(), row["reasons"].split())
    cols = ["prod_name", "product_type_name", "colour_group_name"]
    return {"products": [{"rank": i, "article_id": a, **items.loc[a, cols], "reason": REASONS[r]}
                         for i, (a, r) in enumerate(picked, 1)]}


if __name__ == "__main__":
    mcp.run()
