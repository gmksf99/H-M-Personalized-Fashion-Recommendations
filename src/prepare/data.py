"""모든 단계가 함께 쓰는 표본 읽기와 시간 기준 분할."""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"
WEEK = pd.Timedelta(days=7)


def load_transactions():
    return pd.read_csv(
        DATA / "transactions_small.csv",
        dtype={"customer_id": str, "article_id": str},
        parse_dates=["t_dat"],
    )


def split(tx):
    """마지막 7일은 최종 평가(test), 그 직전 7일은 검증(valid), 나머지는 학습(train)."""
    test_start = tx["t_dat"].max() - WEEK + pd.Timedelta(days=1)
    valid_start = test_start - WEEK
    train = tx[tx["t_dat"] < valid_start]
    valid = tx[(tx["t_dat"] >= valid_start) & (tx["t_dat"] < test_start)]
    test = tx[tx["t_dat"] >= test_start]
    assert train["t_dat"].max() < valid["t_dat"].min(), "학습과 검증 기간이 겹침"
    assert valid["t_dat"].max() < test["t_dat"].min(), "검증과 최종 평가 기간이 겹침"
    assert len(train) + len(valid) + len(test) == len(tx), "분할 중 빠지거나 중복된 행이 있음"
    return train, valid, test


def last_months(history, target_start, months):
    """예측할 주의 시작일 이전 N개월 기록만 남긴다. 시작일 당일부터는 절대 포함하지 않는다."""
    start = target_start - pd.DateOffset(months=months)
    return history[(history["t_dat"] >= start) & (history["t_dat"] < target_start)]
