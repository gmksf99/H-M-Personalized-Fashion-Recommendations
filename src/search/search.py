"""5단계: 상품 1,000개를 다국어 임베딩으로 검색한다.

python -m src.search.search "따뜻한 겨울 스웨터"
"""
import hashlib
import sys

import numpy as np
import pandas as pd

from src.prepare.data import DATA

# 비교한 모델: (질문 앞에 붙일 말, 상품 글 앞에 붙일 말). e5 계열만 앞말을 붙이도록 학습되었다
MODELS = {
    "intfloat/multilingual-e5-small": ("query: ", "passage: "),
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": ("", ""),
    "intfloat/multilingual-e5-base": ("query: ", "passage: "),
    "BAAI/bge-m3": ("", ""),
}
MODEL = "BAAI/bge-m3"  # eval_search.py choose로 골랐다
N_ITEMS = 1000
SEED = 42


def load_items():
    items = pd.read_csv(DATA / "articles_small.csv", dtype=str, keep_default_na=False)
    return items.sample(N_ITEMS, random_state=SEED).reset_index(drop=True)


def to_text(row, with_type=True):
    """임베딩에 넣을 글. 설명이 비어 있으면 나머지만 쓴다.

    상품 종류와 상품군이 없으면 "속옷", "신발"처럼 넓은 말로 찾을 수 없다. 설명에는 "bra", "trunks"만 있기 때문이다.
    """
    kind = f" Type: {row['product_type_name']}, {row['product_group_name']}." if with_type else ""
    text = f"{row['prod_name'].strip()}.{kind} Color: {row['colour_group_name'].strip()}."
    desc = row["detail_desc"].strip()
    return f"{text} {desc}" if desc else text


class ProductSearch:
    def __init__(self, model=MODEL, with_type=True):
        """with_type=False는 상품 종류를 넣기 전의 검색으로, 비교할 때만 쓴다."""
        from sentence_transformers import SentenceTransformer

        self.items = load_items()
        self.texts = self.items.apply(to_text, axis=1, with_type=with_type).tolist()
        self.name = model
        self.query_prefix, self.item_prefix = MODELS[model]
        self.model = SentenceTransformer(model, device="cpu")
        self.model.max_seq_length = 256  # 가장 긴 설명도 649자라 충분하다
        self.vectors = self._item_vectors()

    def _item_vectors(self):
        """상품 벡터는 한 번만 계산해 저장한다. 상품 글이나 모델이 바뀌면 다시 계산한다."""
        key = hashlib.sha256("\n".join([self.name, *self.texts]).encode()).hexdigest()[:16]
        path = DATA / f"item_vectors_{key}.npy"
        if not path.exists():
            vectors = self.model.encode([self.item_prefix + t for t in self.texts], normalize_embeddings=True, batch_size=32)
            np.save(path, vectors)
        return np.load(path)

    def search(self, question, k=5):
        """질문과 의미가 가까운 상품 k개. 벡터 길이가 1이라 내적이 곧 코사인 유사도다."""
        q = self.model.encode(self.query_prefix + question, normalize_embeddings=True)
        scores = self.vectors @ q
        best = np.argsort(-scores, kind="stable")[:k]
        cols = ["article_id", "prod_name", "product_type_name", "colour_group_name", "detail_desc"]
        return self.items.loc[best, cols].assign(score=scores[best])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    for r in ProductSearch().search(sys.argv[1]).itertuples():
        print(f"{r.score:.3f} {r.article_id} {r.prod_name} / {r.product_type_name} / {r.colour_group_name}\n      {r.detail_desc[:100]}")
