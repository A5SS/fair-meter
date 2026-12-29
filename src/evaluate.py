import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from blend import PREDICTIONS
from clean import ROOT
from compare_trees import groups
from dataset import MODELS, RUNS, Dataset, load
from metrics import ClusterBootstrap, full_score, weighted_median, weighted_r2

TABLES = ROOT / "reports" / "tables"
TESTED = RUNS / "tested.parquet"
LEVELS = np.arange(0.1, 1.0, 0.1).round(1).tolist() + [0.95]
TIERS = ["high", "good", "medium", "low"]
BENCHMARK = {
    "city_median": "City median",
    "district_median": "District median",
    "ridge": "Ridge regression",
    "anchor": "Weighted comparables",
    "forest": "Random forest",
    "network-tabular": "Network, tabular only",
    "network-mean": "Network, mean of sales",
    "attention-7": "Attention network",
    "lightgbm-7": "LightGBM",
    "blend": "Final blend",
}


def save(name: str, rows: list[dict]) -> None:
    pl.DataFrame(rows).write_csv(TABLES / f"{name}.csv", float_precision=6)


def run(path: Path) -> np.ndarray:
    return np.load(path)["guess"].astype(np.float64)


def feature(data: Dataset, name: str, rows: np.ndarray) -> np.ndarray:
    values = data.x[rows, data.names.index(name)].astype(np.float64)
    return np.where(np.isnan(values), data.anchor[rows], values)


def predictions(data: Dataset) -> dict[str, np.ndarray]:
    simple = {name: feature(data, name, data.test) for name in ("city_median", "district_median", "anchor")}
    trained = {name: run(RUNS / f"{name}.npz") for name in BENCHMARK if name not in simple and name != "blend"}
    return simple | trained | {"blend": np.load(PREDICTIONS)["blend"].astype(np.float64)}


def benchmark(truth: np.ndarray, guesses: dict[str, np.ndarray], boot: ClusterBootstrap) -> None:
    final = np.abs(guesses["blend"] - truth)
    rows = []
    for key, name in BENCHMARK.items():
        guess = guesses[key]
        gap = np.abs(guess - truth) - final
        r2 = boot.interval(weighted_r2(truth, guess))
        error = boot.interval(weighted_median(np.abs(np.expm1(guess - truth))))
        behind = boot.interval(lambda weight, gap=gap: np.average(gap, weights=weight))
        ends = {
            f"{part}_{end}": value
            for part, span in {"r2": r2, "median_error": error, "mae_gap": behind}.items()
            for end, value in zip(("low", "high"), span, strict=True)
        }
        rows.append({"model": name, **full_score(truth, guess), "mae_gap": gap.mean(), **ends})
    save("benchmark", rows)


def seeds(truth: np.ndarray) -> None:
    rows = []
    for family in ("lightgbm", "attention"):
        results = [full_score(truth, run(path)) for path in sorted(RUNS.glob(f"{family}-[0-9]*.npz"))]
        for measure in ("r2", "median_error", "mae_log"):
            values = [result[measure] for result in results]
            spread = {"mean": np.mean(values), "std": np.std(values, ddof=1)}
            rows.append({"model": family, "measure": measure, "seeds": len(values), **spread})
    save("seeds", rows)


def ablation(truth: np.ndarray, full: np.ndarray, boot: ClusterBootstrap) -> None:
    rows = []
    for path in sorted(RUNS.glob("without-*.npz")):
        guess = run(path)
        gap = np.abs(guess - truth) - np.abs(full - truth)
        low, high = boot.interval(lambda weight, gap=gap: np.average(gap, weights=weight))
        rows.append(
            {
                "removed": path.stem.removeprefix("without-"),
                **full_score(truth, guess),
                "mae_gap": gap.mean(),
                "mae_gap_low": low,
                "mae_gap_high": high,
            }
        )
    save("ablation", sorted(rows, key=lambda row: -row["mae_gap"]))


def size(data: Dataset, truth: np.ndarray, full: np.ndarray) -> None:
    rows = [{"rows_used": len(data.train), **full_score(truth, full)}]
    for path in RUNS.glob("size-*.npz"):
        rows.append({"rows_used": int(np.load(path)["count"]), **full_score(truth, run(path))})
    save("training_size", sorted(rows, key=lambda row: row["rows_used"]))


def rolling(data: Dataset) -> None:
    rows = []
    for path in sorted(RUNS.glob("rolling-*.npz")):
        test = np.load(path)["rows"]
        simple = {"District median": "district_median", "Weighted comparables": "anchor"}
        guesses = {name: feature(data, column, test) for name, column in simple.items()} | {"LightGBM": run(path)}
        for name, guess in guesses.items():
            rows.append(
                {"quarter": path.stem.removeprefix("rolling-"), "model": name, **full_score(data.y[test], guess)}
            )
    save("rolling", rows)


def reliability(data: Dataset) -> None:
    boosting, network = np.load(MODELS / "boosting.npz"), np.load(MODELS / "network.npz")
    share = json.loads((MODELS / "settings.json").read_text())["share"]
    blend = share * boosting["known"] + (1 - share) * network["known"]
    truth, doubt = data.y[np.r_[data.valid, data.test]], boosting["doubt"]
    relative = np.abs(blend - truth) / doubt
    valid, test = slice(0, len(data.valid)), slice(len(data.valid), None)
    rows = []
    for level in LEVELS:
        stretch = np.quantile(relative[valid], level)
        reach = stretch * doubt[test]
        width = float(np.median(np.exp(reach) - np.exp(-reach)))
        rows.append({"promised": level, "held": float((relative[test] <= stretch).mean()), "median_width": width})
    save("calibration", rows)


def importance(data: Dataset) -> None:
    model = lgb.Booster(model_file=MODELS / "price.txt")
    shuffle = np.random.default_rng(7)
    some = np.sort(shuffle.choice(data.test, 20_000, replace=False))
    x, target = data.x[some], (data.y - data.anchor)[some]
    base = np.abs(model.predict(x) - target).mean()
    rows = []
    for name, members in groups(data.names).items():
        columns = [i for i, n in enumerate(data.names) if n in members]
        added = []
        for _ in range(3):
            mixed = x.copy()
            mixed[:, columns] = x[shuffle.permutation(len(x))][:, columns]
            added.append(np.abs(model.predict(mixed) - target).mean() - base)
        rows.append({"group": name, "added_mae": np.mean(added), "std": np.std(added, ddof=1)})
    save("permutation_importance", sorted(rows, key=lambda row: -row["added_mae"]))
    values = model.predict(x[:3000], pred_contrib=True)[:, :-1]
    np.savez(RUNS / "shap.npz", values=values, x=x[:3000], names=data.names)


def slices(tested: pl.DataFrame) -> None:
    def rows(column: str) -> list[dict]:
        parts = sorted(tested.partition_by(column, as_dict=True).items())
        return [
            {column: key, **full_score(part["truth"].to_numpy(), part["blend"].to_numpy())} for (key,), part in parts
        ]

    for column in ("region", "use", "tier", "quarter"):
        save(f"by_{column}", rows(column))
    areas = (
        tested.filter(pl.col("use") == "سكني")
        .group_by("city", "district_key", "quarter")
        .agg(pl.len().alias("sales"), pl.col("truth", "blend", "anchor").median(), pl.col("district_median").max())
        .filter(pl.col("sales") >= 20)
    )
    areas.write_parquet(RUNS / "districts.parquet")
    truth = areas["truth"].to_numpy()
    named = {"Final blend": "blend", "Weighted comparables": "anchor", "District median": "district_median"}
    save("district_level", [{"model": name, **full_score(truth, areas[c].to_numpy())} for name, c in named.items()])


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    data = load()
    truth = data.y[data.test].astype(np.float64)
    guesses = predictions(data)
    settings, saved = json.loads((MODELS / "settings.json").read_text()), np.load(PREDICTIONS)
    tested = (
        data.frame[data.test]
        .select("region", "city", "district_key", "use", "date", "area")
        .with_columns(
            pl.Series("truth", truth),
            *(pl.Series(name, guess) for name, guess in guesses.items()),
            pl.Series("doubt", saved["doubt"]),
            pl.Series("history", data.x[data.test, data.names.index("district_count")]),
            pl.Series("tier", np.digitize(saved["doubt"], settings["limits"])),
            pl.col("date").dt.quarter().alias("quarter"),
        )
    )
    tested.write_parquet(TESTED)

    boot = ClusterBootstrap(tested["district_key"].to_numpy())
    benchmark(truth, guesses, boot)
    seeds(truth)
    ablation(truth, guesses["lightgbm-7"], boot)
    size(data, truth, guesses["lightgbm-7"])
    rolling(data)
    reliability(data)
    importance(data)
    slices(tested)
    print(re.sub(r"[│┆]", " ", str(pl.read_csv(TABLES / "benchmark.csv").select("model", "r2", "median_error", "cod"))))


if __name__ == "__main__":
    main()
