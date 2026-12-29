from dataclasses import dataclass

import numpy as np
import polars as pl

LAGS = 128
WINDOW = 48
BLOCK = 20_000
FALLBACK = 6.5
EPOCH = pl.date(2020, 1, 1)
CATEGORIES = ["region", "city", "district_key", "use"]

KERNELS = {"twin": (0.03, 365.0), "close": (0.15, 180.0), "similar": (0.4, 120.0), "recent": (2.0, 45.0)}


@dataclass
class Comparables:
    meter: np.ndarray
    area: np.ndarray
    age: np.ndarray
    known: np.ndarray


def prepare(sales: pl.DataFrame) -> pl.DataFrame:
    return sales.with_columns(
        pl.col("meter").log().cast(pl.Float32).alias("log_meter"),
        pl.col("area").log().cast(pl.Float32).alias("log_area"),
        (pl.col("date") - EPOCH).dt.total_days().cast(pl.Int32).alias("day"),
        pl.concat_str("region", "city", "district", separator="|").alias("district_key"),
    )


class History:
    def __init__(self, frame: pl.DataFrame, keys: list[str], quarterly: bool = False):
        group = frame.select(pl.struct(keys).rank("dense").alias("g"))["g"].to_numpy().astype(np.int32)
        self.own_day = frame["day"].to_numpy()
        period = frame["date"].dt.truncate("1q").rank("dense").to_numpy() if quarterly else self.own_day
        rows = np.arange(len(frame), dtype=np.int32)
        order = np.lexsort((rows, self.own_day, group))
        self.group, period = group[order], period[order]
        self.day = self.own_day[order]
        self.meter = frame["log_meter"].to_numpy()[order]
        self.area = frame["log_area"].to_numpy()[order]
        starts = np.r_[True, (self.group[1:] != self.group[:-1]) | (period[1:] != period[:-1])]
        self.first = np.maximum.accumulate(np.where(starts, rows, 0))
        self.place = np.empty_like(rows)
        self.place[order] = rows

    def before(self, rows: slice, lags: int = LAGS) -> Comparables:
        place = self.place[rows]
        source = self.first[place][:, None] - 1 - np.arange(lags, dtype=np.int32)
        known = source >= 0
        source = np.where(known, source, 0)
        known &= self.group[source] == self.group[place][:, None]
        return Comparables(
            meter=np.where(known, self.meter[source], 0).astype(np.float32),
            area=np.where(known, self.area[source], 0).astype(np.float32),
            age=np.where(known, self.own_day[rows][:, None] - self.day[source], 0).astype(np.float32),
            known=known,
        )


def summarise(log_area: np.ndarray, past: Comparables, prefix: str) -> dict[str, np.ndarray]:
    gap = np.abs(past.area - log_area[:, None])
    columns: dict[str, np.ndarray] = {}
    for name, (area_width, age_width) in KERNELS.items():
        weight = np.exp(-gap / area_width - past.age / age_width) * past.known
        total = weight.sum(1)
        safe = np.where(total > 1e-9, total, np.nan)
        mean = (weight * past.meter).sum(1) / safe
        spread = np.sqrt((weight * (past.meter - mean[:, None]) ** 2).sum(1) / safe)
        columns |= {f"{prefix}_{name}": mean, f"{prefix}_{name}_spread": spread, f"{prefix}_{name}_weight": total}
    nearest = np.where(past.known, gap, np.inf).argmin(1)
    rows = np.arange(len(gap))
    any_known = past.known.any(1)
    columns[f"{prefix}_nearest"] = np.where(any_known, past.meter[rows, nearest], np.nan)
    columns[f"{prefix}_nearest_gap"] = np.where(any_known, gap[rows, nearest], np.nan)
    masked = np.where(past.known, past.meter, np.nan)
    with np.errstate(all="ignore"):
        columns[f"{prefix}_median"] = np.where(
            any_known, np.nanmedian(np.where(any_known[:, None], masked, 0), 1), np.nan
        )
    columns[f"{prefix}_last_age"] = np.where(past.known[:, 0], past.age[:, 0], np.nan)
    columns[f"{prefix}_count"] = past.known.sum(1)
    return {name: values.astype(np.float32) for name, values in columns.items()}


def encode(frame: pl.DataFrame) -> tuple[np.ndarray, dict[str, list[str]]]:
    vocabulary = {c: frame[c].unique().sort().to_list() for c in CATEGORIES}
    codes = [frame[c].replace_strict(v, range(len(v)), return_dtype=pl.Int32).to_numpy() for c, v in vocabulary.items()]
    return np.stack(codes, 1), vocabulary


def first_known(*candidates: np.ndarray) -> np.ndarray:
    result = candidates[0].copy()
    for other in candidates[1:]:
        result = np.where(np.isnan(result), other, result)
    return result


def describe(log_area: np.ndarray, district: Comparables, city: Comparables, region: Comparables) -> dict:
    near, wide = summarise(log_area, district, "district"), summarise(log_area, city, "city")
    regional = summarise(log_area, region, "region")["region_similar"]
    fallback = np.full(len(log_area), FALLBACK, np.float32)
    anchor = first_known(near["district_similar"], wide["city_similar"], regional, fallback).astype(np.float32)
    columns = near | wide
    for name in ("close", "twin", "nearest", "median", "recent"):
        columns[f"gap_{name}"] = near[f"district_{name}"] - anchor
    columns["gap_city"] = wide["city_similar"] - anchor
    columns["momentum"] = wide["city_recent"] - wide["city_median"]
    columns["anchor"] = anchor
    return columns


def table(frame: pl.DataFrame, quarterly: bool = False) -> tuple[np.ndarray, list[str], Comparables, np.ndarray]:
    codes, _ = encode(frame)
    log_area = frame["log_area"].to_numpy()
    plain = dict(zip(CATEGORIES, codes.T, strict=True)) | {
        "log_area": log_area,
        "day": frame["day"].to_numpy(),
        "month": frame["date"].dt.month().to_numpy(),
        "round_area": frame["area"].to_numpy() % 25 == 0,
    }
    district = History(frame, ["district_key", "use"], quarterly)
    city = History(frame, ["region", "city", "use"], quarterly)
    region = History(frame, ["region", "use"], quarterly)

    names, x = [], None
    shape = (len(frame), WINDOW)
    kept = Comparables(*(np.zeros(shape, kind) for kind in (np.float16, np.float16, np.float16, bool)))
    for start in range(0, len(frame), BLOCK):
        rows = slice(start, min(start + BLOCK, len(frame)))
        past = district.before(rows)
        columns = describe(log_area[rows], past, city.before(rows), region.before(rows, 32))
        if x is None:
            names = [*plain, *columns]
            x = np.empty((len(frame), len(names)), np.float32)
        for i, values in enumerate([*(column[rows] for column in plain.values()), *columns.values()]):
            x[rows, i] = values
        for target, values in zip(vars(kept).values(), vars(past).values(), strict=True):
            target[rows] = values[:, :WINDOW]
    return x, names, kept, x[:, names.index("anchor")].copy()
