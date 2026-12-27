"""재구매 피처의 EDA: 전에 산 바로 그 상품을 다음 주에 다시 사는지가 피처 값에 따라 달라지는지 본다.

eda_features.py처럼 검증에 쓰는 기간(2020-08-26 ~ 09-15)은 보지 않고 그보다 앞선 8주만 쓴다. 먼저 full_data.py를 실행해야 한다.
"""
import numpy as np
import pandas as pd

from src.eda.eda import BLUE, INK, MUTED, OUT, plt
from src.eda.eda_features import FIRST_VALID, STARTS
from src.prepare.full_data import load_full
from src.recommend.submit import sample_customers


def shrink(total, n, prior, k):
    """기록이 적은 상품의 값은 prior 쪽으로 당긴다."""
    return (total + k * prior) / (n + k)


def pairs_before(tx, start, people=None):
    """start 주에 구매한 고객이 그 전에 산 상품마다 한 줄. again = 그 주에 같은 상품을 다시 샀나."""
    week = tx[(tx["day"] >= start) & (tx["day"] < start + 7)]
    if people is not None:
        week = week[week["c"].isin(people)]
    past = tx[(tx["day"] < start) & tx["c"].isin(week["c"].unique())]
    daily = past.groupby(["c", "a", "day"]).size().rename("qty").reset_index()  # c, a, day 순으로 정렬된다
    g = daily.groupby(["c", "a"]).agg(last=("day", "last"), days=("day", "size"), last_qty=("qty", "last")).reset_index()
    g = g.merge(week[["c", "a"]].drop_duplicates().assign(again=1), how="left").fillna({"again": 0})
    return g.assign(ago=start - g["last"])


def item_gaps(tx):
    """같은 고객이 같은 상품을 다시 살 때까지 걸린 날. day는 다시 산 날."""
    d = tx[["c", "a", "day"]].drop_duplicates().sort_values(["c", "a", "day"])
    c, a, day = (d[k].to_numpy() for k in ("c", "a", "day"))
    same = (c[1:] == c[:-1]) & (a[1:] == a[:-1])
    return pd.DataFrame({"a": a[1:][same], "day": day[1:][same], "log_gap": np.log(day[1:][same] - day[:-1][same])})


def make_table(tx, art, people):
    kind = art["product_type_no"]
    gaps = item_gaps(tx)
    # 상품 재구매율에 쓸 주별 집계 (전체 고객)
    weekly = {s: pairs_before(tx, s).groupby("a")["again"].agg(["sum", "size"]) for s in range(STARTS[0] - 28, STARTS[-1], 7)}
    parts = []
    for start in STARTS:
        t = pairs_before(tx, start, people)
        t["kind"] = t["a"].map(kind)

        r = pd.concat([weekly[start - 7 * i] for i in range(1, 5)]).groupby(level=0).sum()
        by_kind = r.groupby(kind.reindex(r.index)).sum()
        kind_rate = shrink(by_kind["sum"], by_kind["size"], r["sum"].sum() / r["size"].sum(), 50)
        rate = shrink(r["sum"], r["size"], kind.reindex(r.index).map(kind_rate), 20)
        t["item_rate"] = t["a"].map(rate).fillna(t["kind"].map(kind_rate))

        g = gaps[gaps["day"] < start]
        k = g.groupby(g["a"].map(kind))["log_gap"].agg(["sum", "size"])
        kind_gap = shrink(k["sum"], k["size"], g["log_gap"].mean(), 50)
        i = g.groupby("a")["log_gap"].agg(["sum", "size"])
        gap = np.exp(shrink(i["sum"], i["size"], kind.reindex(i.index).map(kind_gap), 10))
        t["due"] = t["ago"] / t["a"].map(gap).fillna(np.exp(t["kind"].map(kind_gap)))

        t["cust_share"] = (t["days"] > 1).groupby(t["c"]).transform("mean")
        # 이 상품 자체가 이미 재구매한 상품이면 고객의 비율도 높아지므로, 이 상품을 뺀 비율도 본다
        n = t.groupby("c")["a"].transform("size")
        t["cust_share_other"] = ((t["days"] > 1).groupby(t["c"]).transform("sum") - (t["days"] > 1)) / (n - 1).replace(0, np.nan)
        parts.append(t.assign(start=start))
    return pd.concat(parts, ignore_index=True)


def main():
    tx, art, customers = load_full()
    tx = tx.loc[tx["day"] < FIRST_VALID, ["c", "a", "day"]]
    t = make_table(tx, art, sample_customers(customers))
    base = t["again"].mean() * 100
    print(f"고객-상품 {len(t):,}쌍, 고객 {t['c'].nunique():,}명, 다시 산 쌍 {t['again'].sum():,.0f}개 ({base:.2f}%)")

    quintile = ["하위 20%", "20~40%", "40~60%", "60~80%", "상위 20%"]
    panels = [
        ("마지막으로 산 뒤 지난 기간", pd.cut(t["ago"], [0, 7, 30, 90, 180, 1000], labels=["1~7일", "8~30일", "31~90일", "91~180일", "181일~"])),
        ("지난 기간 ÷ 상품의 재구매 간격", pd.cut(t["due"], [0, .5, 1, 2, 5, 1e9], labels=["0.5배 이하", "0.5~1배", "1~2배", "2~5배", "5배 초과"])),
        ("이 상품을 산 날의 수", pd.cut(t["days"], [0, 1, 2, 1000], labels=["1일", "2일", "3일 이상"])),
        ("마지막으로 산 날의 수량", pd.cut(t["last_qty"], [0, 1, 2, 1000], labels=["1개", "2개", "3개 이상"])),
        ("상품의 재구매율 순위", pd.qcut(t["item_rate"].rank(method="first"), 5, labels=quintile)),
        ("고객이 다른 상품을 다시 산 비율", pd.cut(t["cust_share_other"], [-1, 0, .05, .1, 1], labels=["0%", "~5%", "5~10%", "10% 초과"])),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6), sharey=True)
    for ax, (title, group) in zip(axes.flat, panels):
        g = t.groupby(group, observed=False)["again"].agg(["mean", "size"])
        g["mean"] *= 100
        weeks = t.groupby([t["start"], group], observed=False)["again"].mean().unstack()
        print(f"\n[{title}]\n{g.assign(배수=g['mean'] / base).round(2).to_string()}")
        print("  첫 칸 > 끝 칸인 주:", int((weeks.iloc[:, 0] > weeks.iloc[:, -1]).sum()), "/", len(weeks))
        ax.bar(g.index.astype(str), g["mean"], color=BLUE, width=0.7)
        ax.axhline(base, color=MUTED, lw=1, ls="--")
        for i, v in enumerate(g["mean"]):
            ax.annotate(f"{v:.1f}%", (i, v), xytext=(0, 4), textcoords="offset points", ha="center", color=INK)
        ax.set_title(title)
        ax.tick_params(axis="x", labelsize=8.5)
        ax.grid(axis="y")
    for ax in axes[:, 0]:
        ax.set_ylabel("다음 주에 다시 산 비율(%)")
    axes[0, 0].margins(y=0.12)
    fig.text(0.5, 1.0, f"점선: 전체 평균 {base:.2f}%", ha="center", color=MUTED)
    fig.tight_layout()
    fig.savefig(OUT / "09_rebuy_features.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 지난 기간이 비슷해도 재구매 간격 대비 경과가 더 알려 주는 것이 있나
    ago = panels[0][1]
    half = t["due"].groupby([t["start"], ago], observed=True).rank(pct=True) > 0.5
    print("\n지난 기간이 같은 구간 안에서, 간격 대비 경과가 짧은 절반 / 긴 절반의 재구매 비율(%)")
    print((t.groupby([ago, half.rename("긴 절반")], observed=True)["again"].mean().unstack() * 100).round(2).to_string())


if __name__ == "__main__":
    main()
