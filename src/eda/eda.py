"""2단계: 재구매, 판매 채널, 나이대별 구매 차이를 본다 (최종 평가 주 제외)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.prepare.data import DATA, last_months, load_transactions, split

OUT = DATA.parent / "outputs"
BLUE, ORANGE = "#257de0", "#f47230"
CHANNEL_COLOR = {1: BLUE, 2: ORANGE}
INK, MUTED, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
AGE_LABELS = ["19세 이하", "20대", "30대", "40대", "50대", "60세 이상"]

plt.rcParams.update({
    "font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": BASE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlepad": 12,
    "grid.color": GRID, "axes.axisbelow": True, "legend.frameon": False,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def repurchase(tx, train, valid):
    print("== 재구매 (같은 고객이 같은 상품을 다른 날 다시 구매)")
    days = tx[["customer_id", "article_id", "t_dat"]].drop_duplicates()
    per_pair = days.groupby(["customer_id", "article_id"]).size()
    repeated = per_pair[per_pair >= 2]
    buyers = tx["customer_id"].nunique()
    print(f"고객-상품 쌍 {len(per_pair):,}개 중 재구매 {len(repeated):,}개 ({len(repeated) / len(per_pair):.1%})")
    n = repeated.index.get_level_values(0).nunique()
    print(f"고객 {buyers:,}명 중 재구매 경험 {n:,}명 ({n / buyers:.1%})")
    visit_days = tx.groupby("customer_id")["t_dat"].nunique()
    multi = (visit_days >= 2).sum()
    print(f"구매일이 2일 이상인 고객 {multi:,}명 중 재구매 경험 {n / multi:.1%}")

    days = days.sort_values(["customer_id", "article_id", "t_dat"])
    gap = days.groupby(["customer_id", "article_id"])["t_dat"].diff().dt.days.dropna()
    print(f"재구매 간격: 중앙값 {gap.median():.0f}일, 7일 이내 {(gap <= 7).mean():.1%}, "
          f"30일 이내 {(gap <= 30).mean():.1%}, 90일 이내 {(gap <= 90).mean():.1%}")

    # 추천 관점: 검증 주에 산 상품이 그 고객의 과거 구매상품인 비율
    truth = valid[["customer_id", "article_id"]].drop_duplicates()
    for months in (3, 6, 13):
        past = last_months(train, valid["t_dat"].min(), months)[["customer_id", "article_id"]].drop_duplicates()
        hit = truth.merge(past)
        print(f"검증 주 정답 {len(truth):,}쌍 중 과거 {months}개월에 산 상품 {len(hit):,}쌍 ({len(hit) / len(truth):.1%}), "
              f"해당 고객 {hit['customer_id'].nunique():,}명")

    fig, ax = plt.subplots(figsize=(8, 4))
    weekly = ((gap - 1) // 7 + 1).value_counts(normalize=True).sort_index() * 100
    weekly = weekly[weekly.index <= 26]
    ax.bar(weekly.index, weekly.values, color=BLUE, width=0.8)
    ax.set(title="같은 상품을 다시 살 때까지 걸린 기간", xlabel="직전 구매 후 경과 주", ylabel="전체 재구매 중 비율(%)")
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax.grid(axis="y")
    ax.annotate(f"{weekly.iloc[0]:.1f}%", (1, weekly.iloc[0]), ha="center", va="bottom", color=INK)
    save(fig, "01_repurchase_gap.png")


def channel(tx, articles):
    print("\n== 판매 채널")
    g = tx.groupby("sales_channel_id")
    basket = tx.groupby(["sales_channel_id", "customer_id", "t_dat"]).size().groupby(level=0).mean()
    table = pd.DataFrame({
        "거래": g.size(), "거래비율%": g.size() / len(tx) * 100, "고객": g["customer_id"].nunique(),
        "가격중앙값": g["price"].median(), "고객-일당 상품수": basket, "나이중앙값(거래)": g["age"].median(),
    })
    print(table.round(4).to_string())
    used = tx.groupby("customer_id")["sales_channel_id"].agg(["min", "max"])
    print(f"고객 구분: 1만 {((used['max'] == 1).mean()):.1%}, 2만 {((used['min'] == 2).mean()):.1%}, "
          f"둘 다 {((used['min'] != used['max']).mean()):.1%}")

    # 마지막 날부터 7일씩 끊어 불완전한 주가 끝에 생기지 않게 한다
    week_end = tx["t_dat"].max() - pd.to_timedelta((tx["t_dat"].max() - tx["t_dat"]).dt.days // 7 * 7, unit="D")
    weekly = tx.groupby([week_end, "sales_channel_id"]).size().unstack(fill_value=0)
    if (tx["t_dat"].max() - tx["t_dat"].min()).days % 7 != 6:
        weekly = weekly.iloc[1:]  # 7일이 안 되는 첫 주 제외
    low = weekly[1].idxmin()
    print(f"채널 1이 가장 적은 주: ~{low:%Y-%m-%d}, 채널1 {weekly.loc[low, 1]:,}행 / 채널2 {weekly.loc[low, 2]:,}행 "
          f"(주간 중앙값 채널1 {weekly[1].median():,.0f} / 채널2 {weekly[2].median():,.0f})")
    all_days = pd.date_range(tx["t_dat"].min(), tx["t_dat"].max())
    for ch in (1, 2):
        empty = all_days.difference(tx.loc[tx["sales_channel_id"] == ch, "t_dat"])
        spring = empty[(empty >= "2020-03-01") & (empty < "2020-06-01")]
        print(f"채널 {ch} 거래가 없는 날 {len(empty)}일" + (
            f", 그중 2020년 봄 {len(spring)}일({spring.min():%Y-%m-%d} ~ {spring.max():%Y-%m-%d})" if len(spring) else ""))
    monthly = tx.groupby([tx["t_dat"].dt.to_period("M"), "sales_channel_id"]).size().unstack()
    print("월별 채널1 비율%:", (monthly[1] / monthly.sum(axis=1) * 100).round(1).to_dict())

    group = tx.merge(articles[["article_id", "product_group_name"]], on="article_id")
    top = group["product_group_name"].value_counts().index[:6]
    share = pd.crosstab(group["product_group_name"], group["sales_channel_id"], normalize="columns").loc[top] * 100
    print("상품군 비율%:\n" + share.round(1).to_string())

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={"width_ratios": [1.3, 1]})
    for ch in (1, 2):
        a.plot(weekly.index, weekly[ch], color=CHANNEL_COLOR[ch], lw=2, label=f"채널 {ch}")
    a.set(title="주간 거래 수", ylabel="거래(행)")
    a.set_ylim(0, weekly.max().max() * 1.2)  # 범례 자리
    a.yaxis.set_major_formatter("{x:,.0f}")
    a.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=2))
    a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%y-%m"))
    a.grid(axis="y")
    a.legend(loc="upper left", ncols=2)
    y = range(len(top))
    for ch, offset in ((1, -0.2), (2, 0.2)):
        bars = b.barh([i + offset for i in y], share[ch], height=0.36, color=CHANNEL_COLOR[ch], label=f"채널 {ch}")
        b.bar_label(bars, fmt="%.1f", padding=3, color=INK, fontsize=9)
    b.set_yticks(list(y), top)
    b.invert_yaxis()
    b.set(title="채널 안에서 상품군이 차지하는 비율", xlabel="%")
    b.legend(loc="lower right")
    save(fig, "02_channel.png")


def age(tx):
    print("\n== 나이대")
    g = tx.groupby("age_group", observed=False)
    table = pd.DataFrame({
        "구매고객": g["customer_id"].nunique(), "거래": g.size(),
        "고객당 거래": g.size() / g["customer_id"].nunique(), "가격중앙값": g["price"].median(),
        "채널2비율%": g["sales_channel_id"].apply(lambda s: (s == 2).mean() * 100),
    })
    table["고객비율%"] = table["구매고객"] / table["구매고객"].sum() * 100
    print(table.round(4).to_string())
    top = tx.groupby("age_group", observed=False)["article_id"].agg(lambda s: set(s.value_counts().index[:12]))
    overall = set(tx["article_id"].value_counts().index[:12])
    print("전체 인기 12개와 겹치는 수:", {k: len(v & overall) for k, v in top.items()})

    known = table.loc[AGE_LABELS]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, title, fmt in [
        (axes[0], "구매고객", "구매 고객 수(명)", "{:,.0f}"),
        (axes[1], "고객당 거래", "고객당 거래 수(행)", "{:.1f}"),
        (axes[2], "채널2비율%", "채널 2 거래 비율(%)", "{:.1f}"),
    ]:
        bars = ax.bar(AGE_LABELS, known[col], color=BLUE, width=0.65)
        ax.bar_label(bars, fmt=fmt, padding=3, color=INK, fontsize=9)
        ax.set_title(title)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    save(fig, "03_age.png")


def main():
    OUT.mkdir(exist_ok=True)
    train, valid, _ = split(load_transactions())
    tx = pd.concat([train, valid])  # 최종 평가 주는 여기서 버린다
    customers = pd.read_csv(DATA / "customers_small.csv", dtype={"customer_id": str}, usecols=["customer_id", "age"])
    articles = pd.read_csv(DATA / "articles_small.csv", dtype={"article_id": str})
    bins = [0, 20, 30, 40, 50, 60, 200]
    customers["age_group"] = (
        pd.cut(customers["age"], bins, right=False, labels=AGE_LABELS).cat.add_categories("알 수 없음").fillna("알 수 없음")
    )
    before = len(tx)
    tx = tx.merge(customers, on="customer_id", validate="many_to_one")
    assert len(tx) == before
    print(f"분석 기간 {tx['t_dat'].min():%Y-%m-%d} ~ {tx['t_dat'].max():%Y-%m-%d}, 거래 {len(tx):,}행\n")

    repurchase(tx, train, valid)
    channel(tx, articles)
    age(tx)


if __name__ == "__main__":
    main()
