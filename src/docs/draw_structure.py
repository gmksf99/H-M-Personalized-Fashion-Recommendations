"""포트폴리오용 프로젝트 구조 그림을 outputs/05_structure.png로 저장한다. 수치는 README에 적은 실행 결과다."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

LIME, INK, GRAY = "#d4ff3a", "#111111", "#595959"
plt.rcParams["font.family"] = "Malgun Gothic"
fig, ax = plt.subplots(figsize=(13, 15.6))
ax.set(xlim=(0, 130), ylim=(0, 156))
ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1)


def box(x, y, w, h, title, text, dark=False, gemini=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=INK if dark else "white", ec=INK, lw=1.4, zorder=3))
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", size=14, weight="bold", color=LIME if dark else INK, zorder=4)
    ax.text(x + w / 2, y + h * 0.29, text, ha="center", va="center", size=10.5, color="white" if dark else GRAY, linespacing=1.35, zorder=4)
    if gemini:
        ax.text(x + 1.5, y + h, "Gemini", ha="left", va="center", size=9.5, weight="bold", color=INK, zorder=5,
                bbox=dict(boxstyle="round,pad=0.3", fc=LIME, ec=INK, lw=1))


def band(y, h, title, x=3, w=124, color="#f1f1f1", size=12.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.5", fc=color, ec="none", zorder=0))
    ax.text(x + 2, y + h - 2.6, title, ha="left", va="center", size=size, weight="bold", color=INK, zorder=4)


def arrow(*points, both=False):
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color=INK, lw=1.6, zorder=2, solid_capstyle="butt")
    ax.annotate("", points[-1], points[-2], arrowprops=dict(arrowstyle="<|-|>" if both else "-|>", color=INK, lw=1.6, shrinkA=0, shrinkB=0, mutation_scale=15), zorder=2)


ax.text(65, 151, "H&M 상품 추천 · 검색 프로젝트 구조", ha="center", va="center", size=24, weight="bold", color=INK)
ax.text(65, 146, "과거 구매로 다음 1주에 살 상품 12개를 추천하고, 한국어 질문으로 상품을 찾는다", ha="center", va="center", size=13, color=GRAY)

band(76, 66, "1. 미리 계산해 두는 부분")
box(35, 126, 60, 11, "H&M 원본 데이터", "거래 31,788,324행 · 상품 · 고객")
box(35, 110, 60, 11, "표본 데이터", "최근 13개월 · 고객 50,992명 · 거래 808,889행 · 상품 46,273개")
arrow((65, 126), (65, 121))
arrow((35, 131.5), (20, 131.5), (20, 104))  # 추천은 전체 고객의 거래로 만든다
arrow((80, 110), (80, 107.5), (98, 107.5), (98, 104))
ax.text(6, 106.5, "추천", size=14, weight="bold", va="center")
ax.text(124, 106.5, "검색", size=14, weight="bold", va="center", ha="right")
box(6, 94, 52, 10, "후보 만들기", "전체 고객의 최근 13개월 거래로, 고객마다 100개")
box(72, 94, 52, 10, "상품 1,000개의 글 만들기", "상품명 · 종류 · 상품군 · 색상 · 설명")
arrow((32, 94), (32, 90.5))
arrow((98, 94), (98, 90.5))
box(6, 78.5, 52, 12, "LightGBM 순위 모델", "구매 고객 30% · 피처 49개로 학습, 12개와 이유 저장\n검증 주 1개 MAP@12 0.0359 (피처 43개는 0.0356)")
box(72, 78.5, 52, 12, "bge-m3 임베딩", "글을 의미 벡터로 바꿔 저장\n테스트 질문 20개 P@5 0.900")

band(3, 69, "2. 사용할 때 움직이는 부분")
band(45, 21.5, "MCP 서버", x=32, w=93, color="#dedede", size=12)
box(36, 47.5, 38, 12, "get_recommendations", "고객 ID → 추천 12개와 이유")
box(82, 47.5, 40, 12, "search_products", "질문을 영어로 번역 → 가까운 상품 5개", gemini=True)
arrow((45, 78.5), (45, 59.5))
arrow((104, 78.5), (104, 59.5))
box(44, 28.5, 42, 11.5, "LangGraph Agent", "질문을 보고 도구를 고르고 답변 작성", dark=True, gemini=True)
arrow((55, 47.5), (55, 40), both=True)
arrow((84, 47.5), (84, 40), both=True)
band(4.5, 19.5, "Streamlit 웹 화면", x=5, w=120, color="#dedede", size=12)
box(8, 6.5, 34, 11.5, "고객별 추천 탭", "산 상품 · 추천 12개 · 이유")
box(48, 6.5, 34, 11.5, "AI에게 질문 탭", "추천과 검색을 말로 요청")
box(88, 6.5, 34, 11.5, "상품 검색 탭", "한국어로 상품 찾기")
arrow((29, 78.5), (29, 18))
arrow((65, 28.5), (65, 18), both=True)
arrow((105, 47.5), (105, 18), both=True)

fig.savefig(Path(__file__).resolve().parents[2] / "outputs" / "05_structure.png", dpi=150, facecolor="white")
