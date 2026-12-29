import sys
from collections.abc import Callable
from dataclasses import replace
from datetime import date

import lightgbm as lgb
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import boosting
from dataset import RUNS, WARM_UP_END, Dataset, between, load, without
from features import CATEGORIES
from metrics import line, score

SEEDS = (7, 8, 9)
FRACTIONS = (0.05, 0.1, 0.25, 0.5)
FIRST_ORIGIN = (2024, 1)
LAST_ORIGIN = (2026, 3)


def record(name: str, data: Dataset, guess: np.ndarray, **extra) -> None:
    np.savez(RUNS / f"{name}.npz", guess=guess.astype(np.float32), rows=data.test, **extra)
    print(line(name, score(data.y[data.test], guess)), flush=True)


def boosted(data: Dataset, train: np.ndarray, seed: int = 7) -> np.ndarray:
    model = boosting.fit_price(data, train, seed=seed)
    return model.predict(data.x[data.test]) + data.anchor[data.test]


def seeds(data: Dataset) -> None:
    for seed in SEEDS:
        record(f"lightgbm-{seed}", data, boosted(data, data.train, seed))
    curve(data)


def curve(data: Dataset) -> None:
    target = data.y - data.anchor
    some = np.random.default_rng(7).choice(data.train, 100_000, replace=False)
    named = {"feature_name": data.names, "categorical_feature": CATEGORIES}
    learn = lgb.Dataset(data.x[data.train], target[data.train], **named)
    parts = [lgb.Dataset(data.x[rows], target[rows], reference=learn, **named) for rows in (some, data.valid)]
    seen: dict = {}
    options = boosting.PARAMS | {"objective": "l1", "metric": "l1"}
    watch = [lgb.record_evaluation(seen)]
    lgb.train(options, learn, 900, valid_sets=parts, valid_names=["train", "valid"], callbacks=watch)
    np.savez(RUNS / "curve-lightgbm.npz", train=seen["train"]["l1"], valid=seen["valid"]["l1"])


def classic(data: Dataset) -> None:
    numeric = [i for i, name in enumerate(data.names) if name not in CATEGORIES]
    middle = np.nanmedian(data.x[data.train][:, numeric], 0)

    def filled(rows: np.ndarray) -> np.ndarray:
        block = data.x[rows][:, numeric]
        return np.where(np.isnan(block), middle, block)

    learn, target, test = filled(data.train), (data.y - data.anchor)[data.train], filled(data.test)
    scale = StandardScaler().fit(learn)
    linear = Ridge(alpha=10.0).fit(scale.transform(learn), target)
    record("ridge", data, linear.predict(scale.transform(test)) + data.anchor[data.test])
    options = {"max_samples": 0.1, "min_samples_leaf": 10, "max_features": 0.4, "n_jobs": 4, "random_state": 7}
    forest = RandomForestRegressor(100, **options).fit(learn, target)
    record("forest", data, forest.predict(test) + data.anchor[data.test])


def groups(names: list[str]) -> dict[str, set[str]]:
    def starting(*starts: str) -> set[str]:
        return {name for name in names if name.startswith(starts)}

    return {
        "district-sales": starting("district_", "gap_") - {"district_key", "gap_city"},
        "city-sales": starting("city_", "gap_city", "momentum"),
        "place-names": {"region", "city", "district_key"},
        "area": {"log_area", "round_area"},
        "time": {"day", "month"},
        "use": {"use"},
    }


def ablation(data: Dataset) -> None:
    for name, dropped in groups(data.names).items():
        record(f"without-{name}", data, boosted(without(data, dropped), data.train))
    direct = replace(without(data, {"anchor"}), anchor=np.zeros_like(data.anchor))
    record("without-anchor", data, boosted(direct, data.train))


def size(data: Dataset) -> None:
    order = np.random.default_rng(7).permutation(data.train)
    for fraction in FRACTIONS:
        rows = np.sort(order[: int(len(order) * fraction)])
        record(f"size-{fraction}", data, boosted(data, rows), count=len(rows))


def quarter(index: int) -> date:
    return date(index // 4, index % 4 * 3 + 1, 1)


def rolling(data: Dataset) -> None:
    first, last = (year * 4 + part - 1 for year, part in (FIRST_ORIGIN, LAST_ORIGIN))
    for index in range(first, last + 1):
        before, start, end = quarter(index - 1), quarter(index), quarter(index + 1)
        train, valid, test = (
            between(data.frame, *span) for span in ((WARM_UP_END, before), (before, start), (start, end))
        )
        moved = replace(data, train=train, valid=valid, test=test)
        record(f"rolling-{start.year}-{index % 4 + 1}", moved, boosted(moved, train))


PARTS: dict[str, Callable[[Dataset], None]] = {
    "seeds": seeds,
    "classic": classic,
    "ablation": ablation,
    "size": size,
    "rolling": rolling,
}

if __name__ == "__main__":
    RUNS.mkdir(parents=True, exist_ok=True)
    PARTS[sys.argv[1]](load())
