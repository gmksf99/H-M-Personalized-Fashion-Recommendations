"""7단계 (1) 피처의 EDA: 최근 관심사와 판매 추세가 다음 주 구매와 관련이 있는지 본다.

여기서 근거를 본 피처를 experiments/features_build.py와 features_compare.py에서 비교해 고른다.
피처 비교에 쓰는 검증 주 3개(2020-08-26 ~ 09-15)는 보지 않고 그보다 앞선 8주만 쓴다. 먼저 full_data.py를 실행해야 한다.
"""
import numpy as np
import pandas as pd

from src.eda.eda import BLUE, INK, MUTED, OUT, plt, save
from src.prepare.full_data import load_full
from src.recommend.submit import sample_customers

FIRST_VALID = (pd.Timestamp("2020-08-26") - pd.Timestamp("2019-01-01")).days
STARTS = [FIRST_VALID - 7 * i for i in range(8, 0, -1)]  # 맞힐 주 8개의 첫날
KEYS = {"section_no": "구역", "department_no": "부서", "product_type_no": "상품 종류"}
AGO = [0, 7, 30, 90, 180, 1000]
AGO_LABELS = ["1~7일", "8~30일", "31~90일", "91~180일", "181일 이상"]


def interest_table(tx, art, people, key):
    """맞힐 주에 구매한 고객이 전에 산 종류마다 한 줄: 며칠 전에 샀나, 그 주에 또 샀나."""
    own = tx[tx["c"].isin(people)][["c", "a", "day"]]
    own = own.assign(key=art[key].to_numpy()[own["a"]])
    parts = []
    for start in STARTS:
        week = own[(own["day"] >= start) & (own["day"] < start + 7)][["c", "key"]].drop_duplicates()
        buyers = week["c"].nunique()
        past = own[(own["day"] < start) & own["c"].isin(week["c"])]
        g = past.groupby(["c", "key"])["day"].agg(["max", "nunique"]).reset_index()
        g["ago"] = start - g["max"]
        g["again"] = g.merge(week, how="left", indicator=True)["_merge"].eq("both").to_numpy()
        # 그 종류의 인기: 같은 주 구매 고객 중 그 종류를 산 비율
        g["usual"] = g["key"].map(week["key"].value_counts() / buyers).fillna(0)
        parts.append(g.assign(start=start))
    return pd.concat(parts, ignore_index=True)


def within_customer(t):
    """같은 고객, 같은 주 안에서 최근 30일에 산 종류와 그 전에 산 종류의 재구매 비율을 비교한다."""
    t = t.assign(recent=t["ago"] <= 30)
    r = t.groupby(["c", "start", "recent"])["again"].mean().unstack().dropna()
    diff = (r[True] - r[False]).groupby(level="c").agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(0)
    boot = [np.divide(*diff[rng.integers(0, len(diff), len(diff))].sum(0)) for _ in range(1000)]
    return r[True].mean(), r[False].mean(), np.percentile(boot, [2.5, 97.5]), len(r), len(diff)


def interest(tx, art, people):
    print("== 최근 관심사: 전에 산 종류를 다음 주에 또 사는 비율")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, (key, name) in zip(axes, KEYS.items()):
        t = interest_table(tx, art, people, key)
        g = t.groupby(pd.cut(t["ago"], AGO, labels=AGO_LABELS), observed=False)[["again", "usual"]].mean() * 100
        n = pd.cut(t["ago"], AGO, labels=AGO_LABELS).value_counts().reindex(AGO_LABELS)
        print(f"[{name}]\n{g.assign(배수=g['again'] / g['usual'], 쌍=n).round(2).to_string()}")
        for label, part in (("전체", t), ("하루만 산 종류", t[t["nunique"] == 1])):
            a, b, ci, rows, people_n = within_customer(part)
            print(f"  같은 고객 안 비교({label}): 30일 이내 {a:.1%}, 그 전 {b:.1%}, 차이 {a - b:+.1%} "
                  f"[{ci[0]:+.1%}, {ci[1]:+.1%}], 고객 {people_n:,}명 {rows:,}건")
        ax.bar(AGO_LABELS, g["again"], color=BLUE, width=0.7, label="그 고객이 또 산 비율")
        ax.plot(AGO_LABELS, g["usual"], "o", color=INK, ms=6, mec="white", label="그 주 구매 고객 전체가 산 비율")
        for i, v in enumerate(g["again"]):
            ax.annotate(f"{v:.1f}%", (i, max(v, g["usual"].iloc[i])), xytext=(0, 5), textcoords="offset points", ha="center", color=INK)
        ax.set(title=f"같은 {name}", xlabel="마지막으로 산 뒤 지난 기간")
        ax.tick_params(axis="x", labelsize=8.5)
        ax.grid(axis="y")
    axes[0].set_ylabel("다음 주에 산 비율(%)")
    axes[0].margins(y=0.12)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.98))
    fig.tight_layout()
    fig.savefig(OUT / "06_recent_interest.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def trend(tx):
    print("== 판매 추세: 최근 3일의 판매 속도와 다음 주 판매")
    parts = []
    for start in STARTS:
        def buyers(low, high):
            return tx[(tx["day"] >= low) & (tx["day"] < high)].groupby("a")["c"].nunique()
        x = pd.DataFrame({"b7": buyers(start - 7, start), "b3": buyers(start - 3, start), "next": buyers(start, start + 7)})
        x = x[x["b7"] >= 20].fillna(0)  # 너무 적게 팔린 상품은 비율이 크게 흔들린다
        x["speed"] = (x["b3"] / 3 + 0.2) / (x["b7"] / 7 + 0.2)  # 모델 피처 item_trend_3d와 같은 식
        x["group"] = pd.qcut(x["speed"], 5, labels=False)
        x["size"] = pd.qcut(x["b7"], 3, labels=["적게 팔림", "중간", "많이 팔림"])
        parts.append(x.assign(ratio=x["next"] / x["b7"], start=start))
    x = pd.concat(parts)
    names = ["하위 20%", "20~40%", "40~60%", "60~80%", "상위 20%"]
    g = x.groupby("group").agg(speed=("speed", "median"), ratio=("ratio", "median"), up=("ratio", lambda r: (r > 1).mean()), n=("ratio", "size"))
    print(g.set_axis(names).round(3).to_string())
    print("판매량별 중앙값:\n" + x.groupby(["size", "group"], observed=True)["ratio"].median().unstack().round(3).to_string())
    print("주별 중앙값:\n" + x.groupby(["start", "group"])["ratio"].median().unstack().round(3).to_string())
    corr = x.groupby("start")[["speed", "ratio"]].apply(lambda d: d["speed"].corr(d["ratio"], method="spearman"))
    print(f"순위 상관(주별): 평균 {corr.mean():.3f}, 최소 {corr.min():.3f}, 최대 {corr.max():.3f}")
    # 두 값 모두 지난 7일 판매량으로 나눠서 생기는 착시를 거른다: 같은 주에 지난 7일 판매량이 비슷한 상품끼리 비교
    x["bin"] = x.groupby("start")["b7"].transform(lambda b: pd.qcut(b.rank(method="first"), 100, labels=False))
    fast = x["speed"].groupby([x["start"], x["bin"]]).rank(pct=True) > 0.5
    pair = x.groupby(["start", "bin", fast.rename("fast")])[["b7", "next"]].mean().unstack()
    print(f"판매량이 비슷한 상품끼리: 지난 7일 평균 {pair['b7'][True].mean():.1f}명(빠름) / {pair['b7'][False].mean():.1f}명(느림), "
          f"다음 주 {pair['next'][True].mean():.1f}명 / {pair['next'][False].mean():.1f}명, "
          f"빠른 쪽이 더 팔린 묶음 {(pair['next'][True] > pair['next'][False]).mean():.1%} (묶음 {len(pair)}개)")
    print("  주별 다음 주 판매 차이:", (pair["next"][True].groupby("start").mean() / pair["next"][False].groupby("start").mean() - 1).map("{:+.1%}".format).tolist())
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(names, g["ratio"], color=BLUE, width=0.7)
    ax.axhline(1, color=MUTED, lw=1, ls="--")
    ax.annotate("1 = 지난주와 같음", (-0.45, 1), xytext=(0, 4), textcoords="offset points", color=MUTED, fontsize=9)
    for i, v in enumerate(g["ratio"]):
        ax.annotate(f"{v:.2f}배", (i, v), xytext=(0, -16), textcoords="offset points", ha="center", color="white", weight="bold")
    ax.set(title="최근 3일에 판매가 빨라진 상품일수록 다음 주에 덜 줄었다", xlabel="최근 3일의 판매 속도 순위 (지난 7일 평균 대비, 오른쪽일수록 빨라짐)",
           ylabel="다음 주 구매 고객 수 ÷ 지난 7일 (중앙값)", ylim=(0, max(1.15, g["ratio"].max() * 1.15)))
    ax.grid(axis="y")
    save(fig, "07_sales_trend.png")


def main():
    tx, art, customers = load_full()
    tx = tx[tx["day"] < FIRST_VALID]
    interest(tx, art, sample_customers(customers))
    trend(tx)


if __name__ == "__main__":
    main()
