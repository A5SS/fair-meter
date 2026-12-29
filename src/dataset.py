from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import polars as pl

from clean import ROOT, SALES
from features import Comparables, prepare, table

MODELS = ROOT / "models"
RUNS = MODELS / "runs"
VALID_START = date(2026, 1, 1)
TEST_START = date(2026, 4, 1)
WARM_UP_END = date(2020, 7, 1)


@dataclass
class Dataset:
    frame: pl.DataFrame
    x: np.ndarray
    names: list[str]
    y: np.ndarray
    comparables: Comparables
    anchor: np.ndarray
    train: np.ndarray
    valid: np.ndarray
    test: np.ndarray


def between(frame: pl.DataFrame, start: date, end: date) -> np.ndarray:
    return np.flatnonzero(frame["date"].is_between(start, end, closed="left").to_numpy())


def training_rows(frame: pl.DataFrame) -> np.ndarray:
    return between(frame, WARM_UP_END, VALID_START)


def load(quarterly: bool = True) -> Dataset:
    frame = prepare(pl.read_parquet(SALES))
    x, names, comparables, anchor = table(frame, quarterly)
    return Dataset(
        frame=frame,
        x=x,
        names=names,
        y=frame["log_meter"].to_numpy(),
        comparables=comparables,
        anchor=anchor,
        train=training_rows(frame),
        valid=between(frame, VALID_START, TEST_START),
        test=between(frame, TEST_START, date.max),
    )


def without(data: Dataset, dropped: set[str]) -> Dataset:
    keep = [i for i, name in enumerate(data.names) if name not in dropped]
    return replace(data, x=data.x[:, keep], names=[data.names[i] for i in keep])
