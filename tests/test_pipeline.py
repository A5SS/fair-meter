from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from clean import COLUMNS, TIDY, keep_market_sales, parse
from features import History, prepare
from metrics import ClusterBootstrap, full_score, score, weighted_median


def sales(rows: list[tuple]) -> pl.DataFrame:
    start = date(2025, 1, 1)
    return prepare(
        pl.DataFrame(
            {
                "region": "الرياض",
                "city": "الرياض",
                "district": [r[3] for r in rows],
                "use": "سكني",
                "date": [start + timedelta(days=r[0]) for r in rows],
                "area": [float(r[1]) for r in rows],
                "meter": [float(r[2]) for r in rows],
            }
        )
    )


def past(frame: pl.DataFrame, quarterly: bool = False):
    return History(frame, ["district_key", "use"], quarterly).before(slice(None), 4)


def test_a_sale_never_sees_its_own_day_or_the_future():
    found = past(sales([(0, 300, 1000, "أ"), (5, 300, 2000, "أ"), (5, 300, 3000, "أ"), (9, 300, 4000, "أ")]))
    assert found.known.sum(1).tolist() == [0, 1, 1, 3]
    assert np.exp(found.meter[1][0]) == pytest.approx(1000, rel=1e-4)
    assert found.age[3].tolist() == [4, 4, 9, 0]


def test_quarterly_history_hides_the_current_quarter():
    found = past(sales([(0, 300, 1000, "أ"), (60, 300, 2000, "أ"), (95, 300, 3000, "أ"), (99, 300, 9000, "أ")]), True)
    assert found.known.sum(1).tolist() == [0, 0, 2, 2]


def test_districts_do_not_mix():
    found = past(sales([(0, 300, 1000, "أ"), (1, 300, 5000, "ب"), (2, 300, 1000, "أ")]))
    assert found.known.sum(1).tolist() == [0, 0, 1]


def test_changing_the_future_does_not_change_the_past():
    rows = [(i * 3, 200 + i, 900 + i, "أ") for i in range(40)]
    changed = rows[:30] + [(d, a * 2, m * 9, p) for d, a, m, p in rows[30:]]
    first, second = past(sales(rows)), past(sales(changed))
    np.testing.assert_array_equal(first.meter[:31], second.meter[:31])


def raw(**changes) -> pl.DataFrame:
    row = {
        "region": "منطقة مكة المكرمة",
        "city": "جدة",
        "district": "جدة/ حي الواحة ",
        "reference": "1",
        "date": "2025/03/02",
        "use": "سكني",
        "properties": "1",
        "price": "1,500,000",
        "area": "600.00",
    }
    return pl.DataFrame([row | changes]).select(TIDY)


def test_parse_reads_numbers_dates_and_names():
    row = parse(raw()).row(0, named=True)
    assert (row["region"], row["city"], row["district"]) == ("مكه المكرمه", "جده", "الواحه")
    assert (row["price"], row["area"], row["date"]) == (1_500_000, 600, date(2025, 3, 2))
    assert parse(raw(date="3/14/2023"))["date"][0] == date(2023, 3, 14)


def test_token_prices_and_bundles_are_dropped():
    assert len(keep_market_sales(parse(raw()))) == 1
    assert len(keep_market_sales(parse(raw(price="1")))) == 0
    assert len(keep_market_sales(parse(raw(properties="4")))) == 0


def test_every_known_header_maps_to_a_tidy_column():
    assert set(COLUMNS.values()) == set(TIDY)


def test_score_of_a_ten_percent_miss():
    truth = np.log(np.array([100.0, 200.0, 400.0]))
    result = score(truth, truth + np.log(1.1))
    assert result["median_error"] == pytest.approx(0.10)
    assert result["within_20"] == 1
    assert score(truth, truth)["r2"] == 1


def test_ratio_measures_of_a_constant_overestimate():
    truth = np.log(np.array([100.0, 200.0, 400.0]))
    result = full_score(truth, truth + np.log(1.2))
    assert result["median_ratio"] == pytest.approx(1.2)
    assert result["cod"] == pytest.approx(0, abs=1e-9)
    assert result["prd"] == pytest.approx(1)


def test_bootstrap_weights_whole_districts():
    values = np.array([1.0, 1.0, 5.0, 5.0])
    boot = ClusterBootstrap(np.array(["a", "a", "b", "b"]), rounds=200)
    low, high = boot.interval(lambda weight: np.average(values, weights=weight))
    assert (low, high) == (1, 5)
    assert weighted_median(values)(np.array([0, 0, 1, 1.0])) == 5
