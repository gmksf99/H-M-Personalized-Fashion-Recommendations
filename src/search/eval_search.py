"""5단계 평가.

python -m src.search.eval_search choose [모델 이름]  모델 선택용 질문 10개로 임베딩 모델 비교
python -m src.search.eval_search [--detail]        테스트 질문 20개로 고른 모델의 검색 품질 확인
python -m src.search.eval_search type              상품 글에 상품 종류를 넣기 전후 비교
python -m src.search.eval_search translate [test]  한국어 질문을 영어로 번역한 뒤 검색 (기본은 선택용 질문, test는 테스트 질문)

모델 비교와 번역 비교는 상품 종류를 넣기 전의 검색으로 한다. 정답 조건은 검색 결과를 보기 전에 정했다. 상품 종류(product_type_name)처럼 임베딩에 넣지 않은
컬럼을 주로 써서, 사람이 붙인 분류로 채점한다.
"""
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.search.search import MODELS, ProductSearch

K = 5
KNIT, TROUSERS = ["Sweater", "Cardigan"], ["Trousers"]
# (질문, 상품 종류, 색상에 들어갈 단어, 추가 조건 {컬럼: 들어갈 단어})
QUESTIONS = [
    ("검은색 원피스", ["Dress"], "Black", {}),
    ("흰색 반팔 티셔츠", ["T-shirt"], "White", {}),
    ("따뜻한 겨울 스웨터", KNIT, "", {}),
    ("청바지", TROUSERS, "", {"graphical_appearance_name": "Denim"}),
    ("금색 귀걸이", ["Earring"], "Gold", {}),
    # 앞의 5개와 같은 뜻의 영어 질문: 언어에 따른 차이를 본다
    ("black dress", ["Dress"], "Black", {}),
    ("white short-sleeved t-shirt", ["T-shirt"], "White", {}),
    ("warm winter sweater", KNIT, "", {}),
    ("jeans", TROUSERS, "", {"graphical_appearance_name": "Denim"}),
    ("gold earrings", ["Earring"], "Gold", {}),
    ("검은색 부츠", ["Boots"], "Black", {}),
    ("줄무늬 티셔츠나 상의", ["T-shirt", "Top", "Vest top", "Sweater", "Blouse", "Shirt"], "", {"graphical_appearance_name": "Stripe"}),
    ("여름에 입을 반바지", ["Shorts"], "", {}),
    ("해변에서 입을 비키니", ["Bikini top", "Swimwear bottom", "Swimsuit"], "", {}),
    ("출근할 때 입을 재킷", ["Blazer", "Jacket"], "", {}),
    ("잠잘 때 입는 잠옷", ["Pyjama set", "Pyjama bottom", "Pyjama jumpsuit/playsuit", "Night gown"], "", {}),
    ("운동할 때 입는 레깅스", ["Leggings/Tights"], "", {}),
    ("물건을 넣고 다닐 가방", ["Bag"], "", {}),
    ("발이 시릴 때 신는 양말", ["Socks"], "", {}),
    ("검은색 치마", ["Skirt"], "Black", {}),
]
# 임베딩 모델을 고를 때만 쓰는 질문. 테스트 질문으로 고르면 점수가 부풀려진다
CHOOSE_QUESTIONS = [
    ("흰색 블라우스", ["Blouse"], "White", {}),
    ("후드티", ["Hoodie"], "", {}),
    ("운동화", ["Sneakers"], "", {}),
    ("브래지어", ["Bra"], "", {}),
    ("검은색 바지", TROUSERS, "Black", {}),
    ("허리띠", ["Belt"], "", {}),
    ("목걸이", ["Necklace"], "", {}),
    ("남색 스웨터", KNIT, "Dark Blue", {}),
    ("머리띠", ["Hair/alice band"], "", {}),
    ("민소매 상의", ["Vest top"], "", {}),
]


# 넓은 말이나 주관적인 말로 된 질문. (질문, 정답 컬럼, 정답 값)
# 앞의 2개는 문제를 찾을 때 이미 본 질문이라 따로 집계한다
GROUP, TYPE = "product_group_name", "product_type_name"
BROAD_QUESTIONS = [
    ("예쁜 속옷", GROUP, ["Underwear"]),
    ("속옷", GROUP, ["Underwear"]),
    ("편한 신발", GROUP, ["Shoes"]),
    ("신발 보여줘", GROUP, ["Shoes"]),
    ("액세서리", GROUP, ["Accessories"]),
    ("귀여운 수영복", GROUP, ["Swimwear"]),
    ("잠옷", GROUP, ["Nightwear"]),
    ("양말이나 스타킹", GROUP, ["Socks & Tights"]),
    ("멋진 상의", GROUP, ["Garment Upper body"]),
    ("하의", GROUP, ["Garment Lower body"]),
    ("선물하기 좋은 주얼리", TYPE, ["Earring", "Necklace", "Ring", "Bracelet"]),
    ("모자", TYPE, ["Hat/beanie", "Cap/peaked", "Hat/brim", "Beanie", "Cap", "Felt hat", "Straw hat", "Bucket hat"]),
]


def relevant(items, types, color, extra):
    ok = items["product_type_name"].isin(types) & items["colour_group_name"].str.contains(color, regex=False)
    for col, word in extra.items():
        ok &= items[col].str.contains(word, regex=False)
    return ok.to_numpy()


def ranks_to_metrics(hits):
    """hits: 순위대로 정답 여부. Precision@5, Hit@5, 첫 정답 순위의 역수(10위까지)."""
    first = np.flatnonzero(hits[:10])
    return hits[:K].mean(), float(hits[:K].any()), 1 / (first[0] + 1) if len(first) else 0.0


def choose(names):
    for name in names:
        s = ProductSearch(name, with_type=False)
        rows = []
        for question, *condition in CHOOSE_QUESTIONS:
            answer = relevant(s.items, *condition)
            assert answer.sum() >= K, question
            rows.append(ranks_to_metrics(answer[s.search(question, k=10).index.to_numpy()]))
        p, hit, mrr = np.mean(rows, axis=0)
        print(f"{name}: P@5 {p:.3f}, Hit@5 {hit:.3f}, MRR@10 {mrr:.3f}")


def translated(questions):
    """같은 질문을 그대로 검색했을 때와 영어로 번역해 검색했을 때를 비교한다."""
    from src.search.rag import Gemini

    s, gemini = ProductSearch(with_type=False), Gemini()
    before, after = [], []
    for question, *condition in questions:
        answer = relevant(s.items, *condition)
        query = gemini.translate(question)
        for rows, text in ((before, question), (after, query)):
            rows.append(ranks_to_metrics(answer[s.search(text, k=10).index.to_numpy()]))
        print(f"  {before[-1][0]:.1f} -> {after[-1][0]:.1f}  {question} => {query}")
    korean = np.array([not q.isascii() for q, *_ in questions])
    for label, rows in (("번역 전", before), ("번역 후", after)):
        rows = np.array(rows)
        for name, part in ((f"전체 {len(rows)}개", rows), (f"한국어 {korean.sum()}개", rows[korean])):
            p, hit, mrr = part.mean(axis=0)
            print(f"{label} {name}: P@5 {p:.3f}, Hit@5 {hit:.3f}, MRR@10 {mrr:.3f}")


def compare_type():
    """질문 번역은 똑같이 하고, 상품 글에 상품 종류와 상품군을 넣기 전후만 바꿔 비교한다."""
    from src.search.rag import Gemini

    old, new, gemini = ProductSearch(with_type=False), ProductSearch(), Gemini()
    items = new.items
    broad = [(q, items[col].isin(values).to_numpy()) for q, col, values in BROAD_QUESTIONS]
    specific = [(q, relevant(items, *condition)) for q, *condition in QUESTIONS]
    for label, rows in [("넓은 질문", broad), ("기존 테스트 질문", specific)]:
        before, after = [], []
        print(label)
        for question, answer in rows:
            assert answer.sum() >= K, question
            query = gemini.translate(question)
            before.append(ranks_to_metrics(answer[old.search(query, k=10).index.to_numpy()]))
            after.append(ranks_to_metrics(answer[new.search(query, k=10).index.to_numpy()]))
            print(f"  {before[-1][0]:.1f} -> {after[-1][0]:.1f}  {question} => {query} ({answer.sum()}개)")
        parts = [(f"전체 {len(rows)}개", slice(None))] + ([("처음 보는 10개", slice(2, None))] if rows is broad else [])
        for name, part in parts:
            for when, r in (("넣기 전", before), ("넣은 후", after)):
                p, hit, mrr = np.array(r)[part].mean(axis=0)
                print(f"{label} {name} {when}: P@5 {p:.3f}, Hit@5 {hit:.3f}, MRR@10 {mrr:.3f}")


def main():
    s = ProductSearch(with_type=False)
    tfidf = TfidfVectorizer()
    keyword = tfidf.fit_transform(s.texts)

    rows, chance = {"임베딩": [], "키워드(TF-IDF)": []}, []
    print("P@5 = 상위 5개 중 정답 비율 [임베딩 / 키워드], 괄호는 1,000개 중 정답 수")
    for question, types, color, extra in QUESTIONS:
        answer = relevant(s.items, types, color, extra)
        assert answer.sum() >= K, f"정답이 {K}개보다 적음: {question} ({answer.sum()})"
        chance.append(answer.mean())
        by_meaning = s.search(question, k=10).index.to_numpy()
        word_scores = (keyword @ tfidf.transform([question]).T).toarray().ravel()
        by_word = np.argsort(-word_scores, kind="stable")[:10]
        rows["임베딩"].append(ranks_to_metrics(answer[by_meaning]))
        # 겹치는 단어가 하나도 없는 상품은 찾은 것으로 치지 않는다
        rows["키워드(TF-IDF)"].append(ranks_to_metrics(answer[by_word] & (word_scores[by_word] > 0)))
        print(f"  {rows['임베딩'][-1][0]:.1f} / {rows['키워드(TF-IDF)'][-1][0]:.1f}  {question} ({answer.sum()}개)")
        if "--detail" in sys.argv:
            for i in by_meaning[:K]:
                r = s.items.loc[i]
                print(f"       {'O' if answer[i] else 'X'} {r['prod_name']} / {r['product_type_name']} / {r['colour_group_name']}")

    english = np.array([q.isascii() for q, *_ in QUESTIONS])
    print(f"\n무작위로 고를 때 기대되는 P@5: {np.mean(chance):.3f}")
    for name, r in rows.items():
        r = np.array(r)
        for label, part in [("전체 20개", r), ("한국어 15개", r[~english]), ("영어 5개", r[english]), ("영어와 같은 뜻의 한국어 5개", r[:5])]:
            p, hit, mrr = part.mean(axis=0)
            print(f"{name} {label}: P@5 {p:.3f}, Hit@5 {hit:.3f}, MRR@10 {mrr:.3f}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["choose"]:
        choose(sys.argv[2:] or MODELS)
    elif sys.argv[1:2] == ["type"]:
        compare_type()
    elif sys.argv[1:2] == ["translate"]:
        translated(QUESTIONS if sys.argv[2:] == ["test"] else CHOOSE_QUESTIONS)
    else:
        main()
