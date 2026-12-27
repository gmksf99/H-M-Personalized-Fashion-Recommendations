"""4단계: 고객별 후보 100개와 피처를 만든다.

모든 계산은 cutoff(예측할 주의 첫날) 이전 거래만 받는다. 속도를 위해 ID는 정수 번호로 바꿔 쓴다.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.prepare.data import DATA, load_transactions

N_CANDIDATES = 100
# 소스별 최대 개수. 남는 자리는 최근 1주 인기상품으로 채워 고객마다 정확히 100개를 맞춘다.
MAX_PAST, MAX_CO, MAX_COLOR, MAX_AGE = 30, 20, 20, 20
AGE_BINS = [0, 20, 30, 40, 50, 60, 200]
ATTRIBUTES = ["product_type_no", "garment_group_no", "index_group_no", "colour_group_code"]
INTERESTS = ["section_no", "department_no", "product_type_no"]  # 최근 관심사를 보는 단위
ITEM_COLUMNS = ATTRIBUTES + ["section_no", "department_no"]
LINK_DAYS, LINK_ITEMS = 90, 20  # 함께 산 상품 점수: 최근 90일 거래에서, 고객이 최근에 산 상품 20개를 기준으로


def load():
    """거래, 상품, 고객을 정수 번호로 바꿔 읽는다. c=고객, a=상품, d=디자인, day=날짜 번호."""
    tx = load_transactions()
    articles = pd.read_csv(DATA / "articles_small.csv", dtype={"article_id": str, "product_code": str})
    customers = pd.read_csv(DATA / "customers_small.csv", dtype={"customer_id": str}, usecols=["customer_id", "age"])
    art = articles[["article_id"] + ITEM_COLUMNS].copy()
    art["d"] = pd.factorize(articles["product_code"])[0]
    customers["age_bin"] = pd.cut(customers["age"], AGE_BINS, right=False, labels=False).fillna(-1).astype(int)
    out = pd.DataFrame({
        "c": pd.Index(customers["customer_id"]).get_indexer(tx["customer_id"]),
        "a": pd.Index(art["article_id"]).get_indexer(tx["article_id"]),
        "day": (tx["t_dat"] - pd.Timestamp("2019-01-01")).dt.days,
        "price": tx["price"], "online": (tx["sales_channel_id"] == 2).astype(float),
    })
    assert (out[["c", "a"]] >= 0).all().all()
    out["d"] = art["d"].to_numpy()[out["a"]]
    out["age_bin"] = customers["age_bin"].to_numpy()[out["c"]]
    return out, art, customers


def top_per(df, by, n):
    """이미 정렬된 표에서 by별 앞의 n개와 순위(1부터)."""
    df = df[["c", "a"]].copy() if by == "c" else df[[by, "a"]].copy()
    df["rank"] = df.groupby(by).cumcount() + 1
    return df[df["rank"] <= n]


def shared_stats(hist, cutoff, art, customers, max_pairs=None):
    """어느 고객을 예측하든 똑같은 통계. 전체 고객을 나눠 예측할 때 한 번만 계산하려고 분리했다.

    max_pairs: 상품마다 함께 산 상품을 점수 순으로 몇 개까지 남길지 (None이면 전부)
    """
    # 최근 1주 인기 (구매 고객 수 기준)
    week = hist[hist["day"] >= cutoff - 7]
    pop = week.groupby("a")["c"].nunique().reset_index(name="n").sort_values(["n", "a"], ascending=[False, True])
    pop = pop["a"].head(N_CANDIDATES + MAX_PAST + MAX_CO + MAX_COLOR + MAX_AGE).to_numpy()

    # 나이대별 최근 2주 인기. 나이를 모르는 고객은 인기상품으로만 채워진다
    two_weeks = hist[(hist["day"] >= cutoff - 14) & (hist["age_bin"] >= 0)]
    by_age = two_weeks.groupby(["age_bin", "a"])["c"].nunique().reset_index(name="n")
    by_age = top_per(by_age.sort_values(["age_bin", "n", "a"], ascending=[True, False, True]), "age_bin", MAX_AGE)

    # 함께 산 상품: 최근 90일에 같은 고객이 같은 날 산 상품 쌍
    basket = hist.loc[hist["day"] >= cutoff - 90, ["c", "day", "a"]].drop_duplicates()
    basket = basket[basket.groupby(["c", "day"])["a"].transform("size") <= 20]  # 대량 구매는 연관성이 약하다
    slim = pd.DataFrame({"b": basket.groupby(["c", "day"]).ngroup().astype("int32"), "a": basket["a"].astype("int32")})
    pairs = slim.merge(slim, on="b", suffixes=("", "2"))
    pairs = pairs[pairs["a"] != pairs["a2"]]
    # 쌍을 숫자 하나로 합쳐 세면 메모리를 훨씬 덜 쓴다
    code, n = np.unique(pairs["a"].to_numpy("int64") * len(art) + pairs["a2"].to_numpy("int64"), return_counts=True)
    code, n = code[n >= 2], n[n >= 2]
    pairs = pd.DataFrame({"a": code // len(art), "a2": code % len(art), "n": n})
    pairs["score"] = pairs["n"] / pairs["a"].map(basket["a"].value_counts())
    if max_pairs:
        pairs = pairs.sort_values(["a", "score", "a2"], ascending=[True, False, True])
        pairs = pairs[pairs.groupby("a").cumcount() < max_pairs]

    sold = hist[hist["day"] >= cutoff - 28].groupby(["d", "a"])["c"].nunique().reset_index(name="n")

    # 상품: 최근 판매량, 추세, 신상품 여부, 가격
    item = hist.groupby("a").agg(first=("day", "min"), last=("day", "max"), item_price=("price", "mean"),
                                 item_online=("online", "mean"))
    item["item_days_since_first"] = cutoff - item.pop("first")
    item["item_days_since_last"] = cutoff - item.pop("last")
    for days in (7, 28):
        item[f"item_buyers_{days}d"] = hist[hist["day"] >= cutoff - days].groupby("a")["c"].nunique()
    item = item.fillna({"item_buyers_7d": 0, "item_buyers_28d": 0})
    item["item_trend"] = (item["item_buyers_7d"] + 1) / (item["item_buyers_28d"] / 4 + 1)
    item["item_age"] = pd.Series(customers["age"].to_numpy()[hist["c"]], index=hist["a"]).groupby(level=0).mean()
    same_age = hist[hist["day"] >= cutoff - 14].groupby(["age_bin", "a"])["c"].nunique().rename("item_buyers_same_age")

    # 디자인: 재구매율 (구매 고객이 적은 디자인은 전체 평균 쪽으로 당긴다)
    days = hist[["c", "d", "day"]].drop_duplicates().groupby(["c", "d"]).size() >= 2
    rate = days.groupby(level="d").agg(["sum", "count"])
    repeat = ((rate["sum"] + 20 * days.mean()) / (rate["count"] + 20)).rename("design_repeat_rate")

    # 판매 추세 (7단계 피처)
    trend = pd.DataFrame({f"item_buyers_{n}d": hist[hist["day"] >= cutoff - n].groupby("a")["c"].nunique()
                          for n in (1, 3, 14)})
    design = pd.DataFrame({f"design_buyers_{n}d": hist[hist["day"] >= cutoff - n].groupby("d")["c"].nunique()
                           for n in (7, 28)})

    return {"trend": trend, "design": design, "pop": pop, "by_age": by_age, "pairs": pairs[["a", "a2", "score"]], "sold": sold,
            "item": item, "same_age": same_age, "repeat": repeat}


def link_stats(hist, cutoff, art):
    """함께 많이 팔린 상품 점수 (7단계 피처). co_score와 달리 다른 날 산 것도 세고 인기 상품의 영향을 줄인다.

    세 표 모두 [산 상품, 후보 상품] = 점수다. item: 같은 고객이 산 상품, next: 산 뒤 1~14일 안에 산 상품, design: 디자인 단위
    """
    recent = hist.loc[hist["day"] >= cutoff - LINK_DAYS, ["c", "a", "d", "day"]]

    def popular(key, n):
        """인기 상품일수록 작아지는 값. 구매 고객이 적은 상품의 점수가 튀지 않게 10명을 더한다."""
        buyers = recent[["c", key]].drop_duplicates()[key].value_counts().reindex(range(n)).fillna(0).to_numpy()
        return sp.diags((1 / np.sqrt(buyers + 10)).astype("float32"))

    def together(key, n):
        bought = recent[["c", key]].drop_duplicates()
        size = bought.groupby("c")[key].transform("size").to_numpy()
        keep = (size >= 2) & (size <= 100)  # 대량 구매는 연관성이 약하다
        bought, size = bought[keep], size[keep]
        row = pd.factorize(bought["c"])[0]
        weight = (1 / np.sqrt(np.log1p(size))).astype("float32")  # 많이 산 고객은 한 쌍의 비중을 줄인다
        table = sp.csr_matrix((weight, (row, bought[key].to_numpy())), shape=(row.max() + 1, n))
        small = popular(key, n)
        out = (small @ (table.T @ table).tocsr() @ small).tocsr()
        out.sort_indices()
        return out

    n = len(art)
    trips = recent[["c", "a", "day"]].drop_duplicates()
    size = trips.groupby("c")["a"].transform("size")
    trips = trips[(size >= 2) & (size <= 50)]
    later = sp.csr_matrix((n, n), dtype="float32")
    for part in range(6):  # 메모리를 아끼려고 고객을 나눠 센다
        p = trips[trips["c"] % 6 == part]
        p = p.merge(p, on="c")
        gap = p["day_y"] - p["day_x"]
        p = p[(gap >= 1) & (gap <= 14) & (p["a_x"] != p["a_y"])]
        later = later + sp.csr_matrix((np.ones(len(p), "float32"), (p["a_x"].to_numpy(), p["a_y"].to_numpy())), shape=(n, n))
    small = popular("a", n)
    later = (small @ later @ small).tocsr()
    later.sort_indices()
    return {"item": together("a", n), "next": later, "design": together("d", art["d"].max() + 1)}


def make_sources(own, stats, targets, art, customers):
    """소스별 (고객, 상품, 순위) 표를 만든다. own은 targets 고객의 과거 거래."""
    past = own.groupby(["c", "a"])["day"].agg(["max", "size"]).reset_index()
    past = past.sort_values(["c", "max", "size", "a"], ascending=[True, False, False, True])
    recent = top_per(past, "c", 15)  # 연관 상품과 다른 색상을 찾을 출발점

    who = pd.DataFrame({"c": targets, "age_bin": customers["age_bin"].to_numpy()[targets]})
    age = who.merge(stats["by_age"], on="age_bin")[["c", "a", "rank"]]

    co = recent[["c", "a"]].merge(stats["pairs"], on="a").groupby(["c", "a2"])["score"].sum().reset_index()
    co = co.rename(columns={"a2": "a"})
    co = co.merge(past[["c", "a"]], how="left", indicator=True).query("_merge == 'left_only'").drop(columns="_merge")
    co = co.sort_values(["c", "score", "a"], ascending=[True, False, True])

    # 구매한 디자인의 다른 색상: 최근 4주에 팔린 적 있는 것만
    designs = recent.assign(d=art["d"].to_numpy()[recent["a"]]).drop_duplicates(["c", "d"])[["c", "d", "rank"]]
    color = designs.merge(stats["sold"], on="d").merge(past[["c", "a"]], how="left", indicator=True)
    color = color.query("_merge == 'left_only'").sort_values(["c", "rank", "n", "a"], ascending=[True, True, False, True])

    pop = stats["pop"]
    return {
        "past": top_per(past, "c", MAX_PAST), "co": top_per(co, "c", MAX_CO),
        "color": top_per(color, "c", MAX_COLOR), "age": age,
        "pop": pd.DataFrame({"c": np.repeat(targets, len(pop)), "a": np.tile(pop, len(targets)),
                             "rank": np.tile(np.arange(1, len(pop) + 1), len(targets))}),
    }, co


def combine(sources, use_color=True):
    """소스를 순서대로 합치고 중복을 없앤 뒤 고객별 100개만 남긴다."""
    order = ["past", "color", "co", "age", "pop"] if use_color else ["past", "co", "age", "pop"]
    cand = pd.concat([sources[s][["c", "a"]] for s in order], ignore_index=True)
    cand = cand.drop_duplicates()
    cand = cand[cand.groupby("c").cumcount() < N_CANDIDATES]
    return cand.sort_values(["c", "a"], ignore_index=True)


def add_features(cand, own, stats, cutoff, sources, co, art, customers):
    """후보마다 상품 인기, 고객 성향, 둘의 관계를 나타내는 피처를 붙인다."""
    x = cand.copy()
    for col in ["d"] + ATTRIBUTES:
        x[col] = art[col].to_numpy()[x["a"]]
    x["age"] = customers["age"].to_numpy()[x["c"]]
    x["age_bin"] = customers["age_bin"].to_numpy()[x["c"]]

    x = x.join(stats["item"], on="a")
    x["age_gap"] = (x["age"] - x["item_age"]).abs()
    x = x.join(stats["same_age"], on=["age_bin", "a"]).fillna({"item_buyers_same_age": 0})
    x = x.join(stats["repeat"], on="d")

    # 고객: 구매량, 최근성, 가격대
    cust = own.groupby("c").agg(cust_items=("a", "size"), cust_days=("day", "nunique"), last=("day", "max"),
                                cust_price=("price", "mean"), cust_online=("online", "mean"))
    cust["cust_days_since_last"] = cutoff - cust.pop("last")
    x = x.join(cust, on="c")
    x["cust_items"] = x["cust_items"].fillna(0)
    x["price_ratio"] = x["item_price"] / x["cust_price"]

    # 고객 x 상품/디자인: 몇 번, 며칠 전에 샀나
    for key, name in (("a", "same_item"), ("d", "same_design")):
        g = own.groupby(["c", key])["day"].agg(["size", "max"])
        g[f"{name}_days_ago"] = cutoff - g.pop("max")
        x = x.join(g.rename(columns={"size": f"{name}_count"}), on=["c", key])
        x[f"{name}_count"] = x[f"{name}_count"].fillna(0)

    # 고객 x 속성: 고객이 산 것 중 같은 종류/고객층/색상의 비율
    own_attr = own[["c", "a"]].copy()
    for col in ATTRIBUTES:
        own_attr[col] = art[col].to_numpy()[own_attr["a"]]
        share = own_attr.groupby(["c", col]).size() / own_attr.groupby("c").size()
        x = x.join(share.rename(f"share_{col}"), on=["c", col])
        x[f"share_{col}"] = x[f"share_{col}"].fillna(0)

    x = x.merge(co.rename(columns={"score": "co_score"}), on=["c", "a"], how="left").fillna({"co_score": 0})
    x = x.merge(sources["pop"].rename(columns={"rank": "pop_rank"}), on=["c", "a"], how="left")
    assert len(x) == len(cand)
    return x.drop(columns=["d", "age_bin", "item_age"])


def add_recent_features(x, own, stats, cutoff, art):
    """7단계에서 더한 피처: 상품의 판매 추세와 고객의 최근 관심사."""
    n = len(x)
    x = x.join(stats["trend"], on="a")
    x[stats["trend"].columns] = x[stats["trend"].columns].fillna(0)
    x["item_trend_3d"] = (x["item_buyers_3d"] / 3 + 0.2) / (x["item_buyers_7d"] / 7 + 0.2)
    x["d"] = art["d"].to_numpy()[x["a"]]
    x = x.join(stats["design"], on="d").drop(columns="d")
    x[stats["design"].columns] = x[stats["design"].columns].fillna(0)

    # 같은 구역/부서/종류를 며칠 전에 샀고, 최근 30일에 몇 번 샀나
    bought = own[["c", "a", "day"]].copy()
    for col in INTERESTS:
        bought["key"], x["key"] = art[col].to_numpy()[bought["a"]], art[col].to_numpy()[x["a"]]
        ago = (cutoff - bought.groupby(["c", "key"])["day"].max()).rename(f"days_ago_{col}")
        count = bought[bought["day"] >= cutoff - 30].groupby(["c", "key"]).size().rename(f"count_30d_{col}")
        x = x.join(ago, on=["c", "key"]).join(count, on=["c", "key"])
        x[count.name] = x[count.name].fillna(0)
    assert len(x) == n
    return x.drop(columns="key")


def add_link_features(x, own, links, cutoff, art):
    """7단계에서 더한 피처: 고객이 최근에 산 상품들과 후보가 얼마나 함께 팔렸나. 14일마다 비중을 절반으로 줄인다."""
    bought = own.groupby(["c", "a"])["day"].max().reset_index()
    bought = bought.sort_values(["c", "day", "a"], ascending=[True, False, True])
    bought = bought[bought.groupby("c").cumcount() < LINK_ITEMS]
    bought["weight"] = 0.5 ** ((cutoff - bought["day"]) / 14)
    bought["last"] = bought["day"] == bought.groupby("c")["day"].transform("max")

    design, n = art["d"].to_numpy(), len(x)
    out = np.zeros((n, 5), "float32")
    c, a = x["c"].to_numpy(), x["a"].to_numpy()
    people = np.unique(c)
    for part in np.array_split(people, max(1, len(people) // 2500)):  # c 순서로 정렬된 후보를 고객별로 잘라 쓴다
        lo, hi = np.searchsorted(c, part[0]), np.searchsorted(c, part[-1], "right")
        rows = pd.DataFrame({"c": c[lo:hi], "to": a[lo:hi], "row": np.arange(hi - lo)}).merge(bought, on="c")
        i, j, row, weight = (rows[k].to_numpy() for k in ("a", "to", "row", "weight"))

        def total(values):
            return np.bincount(row, values, hi - lo)

        item = np.asarray(links["item"][i, j]).ravel() * (i != j)
        later = np.asarray(links["next"][i, j]).ravel() * (i != j)
        same = np.asarray(links["design"][design[i], design[j]]).ravel() * (design[i] != design[j])
        best = np.zeros(hi - lo)
        np.maximum.at(best, row, item)
        out[lo:hi] = np.column_stack([total(item * weight), best, total(item * rows["last"].to_numpy()),
                                      total(later * weight), total(same * weight)])
    x[["link_sum", "link_max", "link_last_trip", "link_next", "link_design"]] = out
    x["link_rank"] = x.groupby("c")["link_sum"].rank(ascending=False, method="min")
    return x


def candidates_for(own, stats, cutoff, targets, art, customers, use_color=True, features=True, recent=False):
    """targets 고객의 후보와 피처. 정답이 필요 없어서 제출용 예측에도 쓴다. recent=True면 7단계 피처도 붙인다.

    recent=True일 때는 stats["links"]에 link_stats의 결과가 있어야 한다.
    """
    sources, co = make_sources(own, stats, targets, art, customers)
    cand = combine(sources, use_color)
    if features:
        cand = add_features(cand, own, stats, cutoff, sources, co, art, customers)
    if recent:
        cand = add_recent_features(cand, own, stats, cutoff, art)
        cand = add_link_features(cand, own, stats["links"], cutoff, art)
    return cand, sources


def build(tx, start, art, customers, use_color=True, features=True, buyers=None, max_pairs=None):
    """start일부터 7일을 맞히기 위한 후보, 피처, 정답을 만든다. buyers를 주면 그 고객만 대상으로 한다."""
    target = tx[(tx["day"] >= start) & (tx["day"] < start + 7)]
    if buyers is not None:
        target = target[target["c"].isin(buyers)]
    hist = tx[tx["day"] < start]  # 아래 계산은 모두 hist만 본다
    truth = target[["c", "a"]].drop_duplicates()
    targets = np.sort(truth["c"].unique())
    stats = shared_stats(hist, start, art, customers, max_pairs)
    own = hist[hist["c"].isin(targets)]
    cand, sources = candidates_for(own, stats, start, targets, art, customers, use_color, features)
    cand = cand.merge(truth.assign(label=1), on=["c", "a"], how="left")
    cand["label"] = cand["label"].fillna(0).astype(int)
    return cand, truth, sources
