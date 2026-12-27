"""웹 화면: 고객별 추천, 상품 검색, AI에게 질문.

python -m streamlit run src/web/app.py
"""
import asyncio
import json
import sys
import threading
from html import escape

import numpy as np
import pandas as pd
import streamlit as st

from src.agent.agent import ask, build_agent, open_tools
from src.recommend.candidates import load
from src.prepare.data import DATA
from src.web.drawings import draw
from src.recommend.make_recommendations import PATH, REASONS

# 예시 고객: (나이 이상, 나이 미만, 구매 수 이상, 구매 수 이하)
EXAMPLES = {
    "A": (20, 30, 40, 60), "B": (30, 40, 15, 25), "C": (40, 50, 8, 12), "D": (50, 60, 15, 25), "E": (60, 70, 2, 3),
}
LIME = "#d4ff3a"
STYLE = """<style>
.stApp {background:#f3f3f3}
[data-testid="stHeader"] {background:transparent; height:0}
[data-testid="stMainBlockContainer"] {max-width:1180px; padding:0 0 48px; margin:28px auto; background:#fff; box-shadow:0 0 18px #0001; color:#111}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {gap:0}
[data-testid="stElementContainer"]:has(> [data-testid="stHtml"] > script), [data-testid="stElementContainer"]:has(> [data-testid="stHtml"] > style) {display:none}
.banner {background:#000; color:#fff; text-align:center; font-size:.8rem; padding:9px 12px; word-break:keep-all}
/* 메뉴: 왼쪽은 라임색 이름표, 오른쪽은 탭 */
[data-testid="stTabs"] [role="tablist"] {display:flex; justify-content:flex-end; gap:0; border:1px solid #111; border-width:1px 0; min-height:46px}
[data-testid="stTabs"] [role="tablist"]::before {content:"H&M 추천"; background:LIME; font-weight:900; display:flex; align-items:center; padding:0 34px; margin-right:auto; border-right:1px solid #111; color:#111; white-space:nowrap}
[data-testid="stTabs"] [role="tab"] {height:46px; padding:0 26px; margin:0; border-left:1px solid #111; color:#111}
[data-testid="stTabs"] [role="tab"]:hover {background:#f3f3f3; color:#111}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {background:#111; color:#fff}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p {font-weight:700}
[data-testid="stTabs"] [role="tab"]:focus-visible {outline:3px solid #257de0; outline-offset:-3px}
[data-testid="stTabs"] [role="tabpanel"] {padding:20px 48px}
.hero {text-align:center; padding:14px 0 10px}
.hero h1 {font-size:2.7rem; font-weight:900; letter-spacing:-.02em; line-height:1.15; margin:0 0 10px; padding:0; color:#111}
.hero p {display:inline-block; background:LIME; padding:4px 18px; margin:0; font-size:.95rem; color:#111}
.section {text-align:center; font-size:1.35rem; font-weight:900; margin:30px 0 16px; padding:0; color:#111}
.goods {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:26px 24px; margin:0 !important; padding:0 !important; list-style:none; color:#111}
.goods li {margin:0 !important; padding:0 !important; min-width:0}
.goods:not(.small):has(> li:nth-child(5):last-child) {grid-template-columns:repeat(5,minmax(0,1fr))}
.goods.small {grid-template-columns:repeat(6,minmax(0,1fr)); gap:4px}
.photo {position:relative; background:#ebebeb; aspect-ratio:5/6; display:flex; align-items:center; justify-content:center; margin-bottom:10px}
.small .photo {aspect-ratio:1}
.photo img {width:80%; height:auto}
.badge {position:absolute; top:0; left:0; background:#000; color:LIME; font-size:.76rem; padding:4px 9px}
.goods b, .goods span {display:block; overflow-wrap:anywhere}
.goods b {font-size:.93rem} .goods span {font-size:.82rem; color:#595959; margin-top:2px}
.small b, .small span {padding:0 6px} .small b {font-size:.84rem} .small span {font-size:.76rem}
[data-testid="stFormSubmitButton"] button {background:#111; color:LIME; border:0; border-radius:0; font-weight:700; padding:8px 28px}
[data-testid="stFormSubmitButton"] button:hover {background:LIME; color:#111}
[data-testid="stForm"] {border-radius:0; border-color:#111}
@media (max-width:760px) {
  [data-testid="stMainBlockContainer"] {margin:0 auto}
  [data-testid="stTabs"] [role="tablist"] {flex-wrap:wrap; justify-content:stretch}
  [data-testid="stTabs"] [role="tablist"]::before {flex:1 0 100%; justify-content:center; min-height:42px; border-right:0; border-bottom:1px solid #111}
  [data-testid="stTabs"] [role="tab"] {flex:1; padding:0 6px; justify-content:center}
  [data-testid="stTabs"] [role="tab"]:first-of-type {border-left:0}
  [data-testid="stTabs"] [role="tabpanel"] {padding:16px}
  .hero h1 {font-size:1.9rem}
  .goods, .goods:not(.small):has(> li:nth-child(5):last-child) {grid-template-columns:repeat(2,minmax(0,1fr)); gap:20px 12px} .goods.small {grid-template-columns:repeat(3,minmax(0,1fr))}
}
</style>""".replace("LIME", LIME)


def hero(title, note):
    st.html(f'<div class="hero"><h1>{escape(title)}</h1><p>{escape(note)}</p></div>')


def section(title):
    st.html(f'<h2 class="section">{escape(title)}</h2>')


def goods(rows, small=False):
    """상품 목록. rows: (이름, 종류, 색상, 배지에 쓸 말, 이름 아래에 덧붙일 말)"""
    html = "".join(
        f'<li><div class="photo">{draw(kind, color)}{f"<div class=badge>{escape(badge)}</div>" if badge else ""}</div>'
        f"<b>{escape(name)}</b><span>{escape(kind)} · {escape(color)}</span>{f'<span>{escape(note)}</span>' if note else ''}</li>"
        for name, kind, color, badge, note in rows
    )
    st.html(f'<ul class="goods{" small" if small else ""}">{html}</ul>')


class Assistant:
    """MCP 서버 하나를 켜 두고 검색 탭과 AI 탭이 함께 쓴다. 비동기 코드라 별도 스레드에서 돌린다."""

    def __init__(self):
        # Windows에서 다른 프로그램(MCP 서버)을 켜려면 Proactor 루프가 필요하다
        self.loop = asyncio.ProactorEventLoop() if sys.platform == "win32" else asyncio.new_event_loop()
        self.ready, self.error = threading.Event(), None
        threading.Thread(target=self.loop.run_until_complete, args=(self._serve(),), daemon=True).start()
        self.ready.wait(60)
        if self.error or not self.ready.is_set():
            raise RuntimeError("MCP 서버를 켜지 못했습니다") from self.error

    async def _serve(self):
        try:
            async with open_tools() as tools:
                self.tools = {t.name: t for t in tools}
                self.agent = build_agent(tools)
                self.ready.set()
                await asyncio.Event().wait()  # 화면을 끌 때까지 서버를 유지한다
        except Exception as e:
            self.error = e
            self.ready.set()

    def run(self, coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result(timeout=180)

    def search(self, question):
        content = self.run(self.tools["search_products"].ainvoke({"question": question}))
        return json.loads(content if isinstance(content, str) else content[0]["text"])

    def ask(self, question):
        return self.run(ask(self.agent, question))


@st.cache_resource(show_spinner="AI 도구를 준비하는 중입니다")
def assistant():
    return Assistant()


@st.cache_resource(show_spinner="구매 기록을 읽는 중입니다")
def shop():
    """거래, 상품, 고객, 미리 계산한 추천."""
    tx, art, customers = load()
    # 추천에는 표본 고객이 산 적 없는 상품도 나오므로 전체 상품에서 찾는다
    items = pd.read_csv(DATA / "articles.csv", dtype=str, keep_default_na=False).set_index("article_id")
    tx["article_id"] = art["article_id"].to_numpy()[tx["a"]]
    recs = pd.read_csv(PATH, dtype=str).set_index("customer_id")
    counts = tx.groupby("c").size().reindex(customers.index, fill_value=0)
    return {"tx": tx, "customers": customers, "items": items, "recs": recs, "counts": counts}


def example_customers(s):
    """조건에 맞는 첫 번째 고객. 추천이 좋아 보이는 고객을 골라내지 않으려고 규칙으로 정한다."""
    age, n = s["customers"]["age"], s["counts"]
    out = {}
    for name, (low, high, least, most) in EXAMPLES.items():
        c = np.flatnonzero((age >= low) & (age < high) & (n >= least) & (n <= most))[0]
        out[f"고객 {name} · {low}대 · 구매 {n[c]}개"] = int(c)
    return out


def show_recommendations():
    s = shop()
    examples = example_customers(s)
    top = st.container()  # 제목은 고객을 고른 뒤에야 정해지지만 맨 위에 보여준다
    left, right = st.columns(2)
    picked = left.selectbox("예시 고객", list(examples))
    typed = right.text_input("또는 고객 ID 직접 입력", placeholder="64자리 고객 ID").strip()
    c = examples[picked]
    if typed:
        match = np.flatnonzero(s["customers"]["customer_id"] == typed)
        if not len(match):
            st.warning("표본에 없는 고객 ID입니다.")
            return
        c = int(match[0])
    customer_id, age = s["customers"].loc[c, ["customer_id", "age"]]
    who = "이 고객" if typed else picked.split(" · ")[0]
    with top:
        hero(f"{who}을 위한 추천" if typed else f"{who}를 위한 추천",
             f"{'나이 모름' if pd.isna(age) else f'{age:.0f}세'} · 최근 13개월 구매 {s['counts'][c]}개")

    own = s["tx"][s["tx"]["c"] == c]

    def row(a, title="", badge="", note=""):
        item = s["items"].loc[a]
        return f"{title}{item['prod_name']}", item["product_type_name"], item["colour_group_name"], badge, note

    section("최근에 산 상품")
    bought = own.groupby("article_id")["day"].max().reset_index().sort_values(["day", "article_id"], ascending=[False, True]).head(6)
    goods([row(a, note=f"{pd.Timestamp('2019-01-01') + pd.Timedelta(days=day):%Y-%m-%d} 구매")
           for a, day in zip(bought["article_id"], bought["day"])], small=True)

    section("다음 1주 추천 12")
    rec = s["recs"].loc[customer_id]
    picked = zip(rec["article_ids"].split(), rec["reasons"].split())
    goods([row(a, f"{i}. ", REASONS[r]) for i, (a, r) in enumerate(picked, 1)])
    st.caption("검은 배지는 그 상품이 추천 후보에 들어온 경로입니다. 최종 순위는 LightGBM이 여러 정보를 함께 보고 정합니다. "
               "그림은 상품 종류와 색상 이름에 맞춘 것으로, 실제 상품의 모습과 다릅니다.")
    st.caption("추천 모델은 전체 구매 고객의 30%가 6주 동안 산 기록으로 학습했습니다.")


def show_search():
    hero("상품 검색", "한국어로 물어보세요")
    with st.form("search"):
        question = st.text_input("찾는 상품", placeholder="해변에서 입을 비키니")
        go = st.form_submit_button("검색")
    st.caption("상품 1,000개 안에서 찾습니다. 질문은 영어로 번역하기 위해 제미나이로 전송됩니다.")
    if go and question.strip():
        with st.spinner("찾는 중입니다. 첫 검색은 모델을 불러오느라 오래 걸립니다"):
            st.session_state["found"] = assistant().search(question.strip())
    if found := st.session_state.get("found"):
        st.write("영어 검색어:", found["search_query"])
        goods([(p["prod_name"], p["product_type_name"], p["colour_group_name"], "", p["article_id"]) for p in found["products"]])


def show_agent():
    hero("AI에게 질문", "추천과 검색 중 필요한 도구를 AI가 고릅니다")
    st.caption("질문과 도구 결과(고객 ID, 추천 상품, 추천 이유)는 제미나이로 전송됩니다. 이전 대화는 기억하지 못합니다.")
    s = shop()
    ids = {name: s["customers"].loc[c, "customer_id"] for name, c in example_customers(s).items()}
    with st.expander("예시 고객 ID"):
        for name, customer_id in ids.items():
            st.text(name)
            st.code(customer_id, language=None)
    with st.form("agent"):
        question = st.text_input("질문", placeholder="검은색 부츠 찾아줘")
        go = st.form_submit_button("질문하기")
    if go and question.strip():
        with st.spinner("생각하는 중입니다. 첫 질문은 모델을 불러오느라 오래 걸립니다"):
            st.session_state["reply"] = question.strip(), *assistant().ask(question.strip())
    if reply := st.session_state.get("reply"):
        asked, text, calls, made_up = reply
        names = {"search_products": "상품 검색", "get_recommendations": "고객 추천"}
        st.write("**질문:**", asked)
        st.write("**사용한 도구:**", ", ".join(names.get(n, n) for n, _ in calls) or "없음")
        st.markdown(text)
        if made_up:
            st.warning(f"도구 결과에 없는 상품 ID가 답변에 있습니다: {', '.join(made_up)}")


def guarded(show):
    """외부 호출이 실패해도 화면이 멈추지 않게 짧게 알린다. 자세한 오류는 터미널에만 남긴다."""
    try:
        show()
    except Exception as e:
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        st.error("처리하지 못했습니다. 인터넷 연결과 제미나이 키, 사용 한도를 확인한 뒤 다시 시도해 주세요.")


st.set_page_config(page_title="H&M 상품 추천", layout="wide")
# Streamlit 화면은 영어로 표시되어 있어 브라우저가 한국어를 다시 번역해 버린다. 한국어라고 알리고 번역을 막는다
st.html("""<script>
    const page = document.documentElement;
    page.lang = "ko"; page.translate = false; page.classList.add("notranslate");
</script>""", unsafe_allow_javascript=True)
st.html(STYLE)
st.html('<div class="banner">구매 기록으로 2020-09-23부터 7일 동안 살 만한 상품을 예측합니다</div>')
tabs = st.tabs(["고객별 추천", "상품 검색", "AI에게 질문"])
with tabs[0]:
    show_recommendations()
with tabs[1]:
    guarded(show_search)
with tabs[2]:
    guarded(show_agent)
