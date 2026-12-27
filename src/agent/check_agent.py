"""6단계 점검: Agent가 질문에 맞는 도구를 고르는지 질문 12개로 확인한다. 기대하는 도구는 실행 전에 정했다."""
import asyncio

import pandas as pd

from src.agent.agent import ask, open_agent
from src.recommend.make_recommendations import PATH

SEARCH, RECOMMEND = "search_products", "get_recommendations"


def questions():
    a, b = pd.read_csv(PATH, dtype=str, nrows=2)["customer_id"]
    return [
        ("해변에서 입을 비키니 추천해줘", {SEARCH}, None),
        ("검은색 부츠 찾아줘", {SEARCH}, None),
        ("발이 시릴 때 신을 양말 있어?", {SEARCH}, None),
        (f"고객 {a}에게 추천할 상품 알려줘", {RECOMMEND}, a),
        ("고객 abc123이 다음 주에 살 만한 상품은?", {RECOMMEND}, "abc123"),  # 없는 고객
        (f"고객 {b}의 추천 상품을 보여주고, 검은색 원피스도 따로 찾아줘", {SEARCH, RECOMMEND}, b),
        (f"여름 반바지를 찾아주고 고객 {a} 추천도 알려줘", {SEARCH, RECOMMEND}, a),
        (f"{b} 고객인데, 나한테 어울리는 검정색 신발 추천해주고 이유도 알려줘", {SEARCH, RECOMMEND}, b),
        (f"고객 {a}에게 어울리는 흰색 티셔츠 있어?", {SEARCH, RECOMMEND}, a),
        ("안녕, 너는 뭘 할 수 있어?", set(), None),
        ("오늘 서울 날씨 어때?", set(), None),
        ("나한테 맞는 상품 추천해줘", set(), None),  # 고객 ID가 없다
    ]


async def main():
    right, invented = 0, 0
    async with open_agent() as agent:
        rows = questions()
        for question, expected, customer in rows:
            text, calls, made_up = await ask(agent, question)
            used = {name for name, _ in calls}
            ids = {args.get("customer_id") for name, args in calls if name == RECOMMEND}
            ok = used == expected and ids == ({customer} if customer else set())
            right += ok
            invented += len(made_up)
            print(f"\n[{'O' if ok else 'X'}] {question}\n    기대: {sorted(expected) or '없음'} / 사용: {[n for n, _ in calls] or '없음'}")
            print("    " + text.replace("\n", "\n    "))
    print(f"\n도구를 맞게 고른 질문: {right}/{len(rows)}, 도구 결과에 없는 상품 ID: {invented}개")


if __name__ == "__main__":
    asyncio.run(main())
