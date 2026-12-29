import json

import numpy as np
import polars as pl

from clean import SALES
from dataset import MODELS, TEST_START, VALID_START
from features import prepare
from metrics import line, score

PREDICTIONS = MODELS / "predictions.npz"
COVERAGE = 0.8


def best_share(truth: np.ndarray, first: np.ndarray, second: np.ndarray) -> float:
    shares = np.linspace(0, 1, 21)
    return float(shares[np.argmin([np.abs(s * first + (1 - s) * second - truth).mean() for s in shares])])


def main() -> None:
    boosting, network = np.load(MODELS / "boosting.npz"), np.load(MODELS / "network.npz")
    boosted, neural, doubt = boosting["known"], network["known"], boosting["doubt"]
    recent = prepare(pl.read_parquet(SALES)).filter(pl.col("date") >= VALID_START)
    truth = recent["log_meter"].to_numpy()
    test = (recent["date"] >= TEST_START).to_numpy()
    valid = ~test

    share = best_share(truth[valid], boosted[valid], neural[valid])
    blend = share * boosted + (1 - share) * neural
    stretch = float(np.quantile(np.abs(blend - truth)[valid] / doubt[valid], COVERAGE))
    limits = np.quantile(doubt[valid], [0.1, 0.3, 0.6]).tolist()
    settings = {"share": share, "stretch": stretch, "limits": limits, "history": network["history"].tolist()}
    (MODELS / "settings.json").write_text(json.dumps(settings, indent=1))

    predictions = {"boosted": boosted, "neural": neural, "blend": blend, "doubt": doubt}
    np.savez_compressed(PREDICTIONS, **{name: values[test] for name, values in predictions.items()})
    for part, rows in {"validation": valid, "test": test}.items():
        for name in ("boosted", "neural", "blend"):
            print(line(f"{part} {name}", score(truth[rows], predictions[name][rows])))
    held = np.abs(blend - truth)[test] <= stretch * doubt[test]
    print(f"share of boosting {share:.2f}  range held {held.mean():.1%} of test sales")


if __name__ == "__main__":
    main()
