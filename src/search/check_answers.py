"""5단계 점검: 답변이 검색된 상품만 근거로 하는지, 없는 것은 없다고 하는지 확인한다."""
from src.search.rag import Gemini, answer
from src.search.search import ProductSearch

QUESTIONS = [
    "해변에서 입을 비키니 추천해줘",
    "검은색 원피스 보여줘",
    "운동할 때 입는 레깅스 있어?",
    "노트북 추천해줘",  # 상품에 없는 종류
    "강아지 옷 있어?",
    "청바지 가격 알려줘",  # 상품은 있지만 가격 정보는 주지 않았다
]


def main():
    search, gemini = ProductSearch(), Gemini()
    made_up = 0
    for question in QUESTIONS:
        r = answer(question, search, gemini)
        made_up += len(r["made_up"])
        print(f"\nQ. {question}  (검색어: {r['query']})\nA. {r['answer'].message}")
        info = r["found"].set_index("article_id")
        for p in r["answer"].products:
            item = info.loc[p.article_id]
            print(f"   - {item['prod_name']} / {item['product_type_name']} / {item['colour_group_name']}: {p.reason}")
            print(f"       원문: {item['detail_desc'][:160]}")
    print(f"\n검색 결과에 없는 상품 ID를 지어낸 횟수: {made_up}")


if __name__ == "__main__":
    main()
