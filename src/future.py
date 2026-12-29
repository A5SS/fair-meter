from datetime import date

import numpy as np
import polars as pl

from clean import SALES
from dataset import Dataset, training_rows
from features import prepare, table

NEXT_QUARTER = date(2026, 10, 1)
AREAS = [150, 200, 250, 300, 375, 450, 600, 750, 900, 1200, 2000, 5000]
MIN_RECENT_SALES = 5
UNNAMED = ["اخري", "خارج حدود الاحياء"]


def grid(sales: pl.DataFrame) -> pl.DataFrame:
    places = (
        sales.group_by("region", "city", "district", "use")
        .agg((pl.col("date") >= date(2025, 1, 1)).sum().alias("recent"))
        .filter(pl.col("recent") >= MIN_RECENT_SALES, ~pl.col("district").is_in(UNNAMED))
        .sort("region", "city", "district", "use")
    )
    areas = pl.DataFrame({"area": AREAS}, schema={"area": pl.Float64})
    crossed = places.join(areas, how="cross").with_columns(
        pl.lit("").alias("reference"),
        pl.lit(NEXT_QUARTER).alias("date"),
        *(pl.lit(1.0).alias(name) for name in ("properties", "price", "meter")),
    )
    return crossed.select(sales.columns)


def load_future() -> tuple[Dataset, np.ndarray]:
    sales = pl.read_parquet(SALES)
    frame = prepare(pl.concat([sales, grid(sales)]))
    x, names, comparables, anchor = table(frame, quarterly=True)
    empty = np.array([], int)
    train = training_rows(frame)
    data = Dataset(frame, x, names, frame["log_meter"].to_numpy(), comparables, anchor, train, empty, empty)
    return data, np.arange(len(sales), len(frame))
