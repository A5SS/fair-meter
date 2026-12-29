from datetime import date

import lightgbm as lgb
import numpy as np

from dataset import MODELS, VALID_START, WARM_UP_END, Dataset, between, load
from features import CATEGORIES
from future import load_future

DOUBT_START = date(2025, 1, 1)

PARAMS = {
    "learning_rate": 0.05,
    "num_leaves": 255,
    "min_data_in_leaf": 60,
    "feature_fraction": 0.6,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 5.0,
    "cat_smooth": 30,
    "max_bin": 255,
    "seed": 7,
    "num_threads": 4,
    "verbosity": -1,
}


def fit(
    data: Dataset, target: np.ndarray, options: dict, rounds: int, train: np.ndarray, valid: np.ndarray
) -> lgb.Booster:
    named = {"feature_name": data.names, "categorical_feature": [n for n in CATEGORIES if n in data.names]}
    learn = lgb.Dataset(data.x[train], target[train], **named)
    check = lgb.Dataset(data.x[valid], target[valid], reference=learn, **named)
    stop = lgb.early_stopping(60, verbose=False)
    return lgb.train(PARAMS | options, learn, rounds, valid_sets=[check], callbacks=[stop])


def fit_price(data: Dataset, train: np.ndarray, rounds: int = 1200, seed: int = 7) -> lgb.Booster:
    options = {"objective": "l1", "metric": "l1", "seed": seed}
    return fit(data, data.y - data.anchor, options, rounds, train, data.valid)


def fit_doubt(data: Dataset, rounds: int) -> lgb.Booster:
    past = between(data.frame, WARM_UP_END, DOUBT_START)
    unseen = between(data.frame, DOUBT_START, VALID_START)
    earlier = fit_price(data, past, rounds)
    error = np.zeros(len(data.y), np.float32)
    rows = np.r_[unseen, data.valid]
    error[rows] = np.abs(earlier.predict(data.x[rows]) + data.anchor[rows] - data.y[rows])
    options = {"objective": "l2", "metric": "l2", "num_leaves": 63}
    return fit(data, np.log(error + 0.02).astype(np.float32), options, 400, unseen, data.valid)


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    data = load()
    price = fit_price(data, data.train)
    price.save_model(MODELS / "price.txt")
    print(f"price model stopped after {price.best_iteration} rounds", flush=True)
    doubt = fit_doubt(data, price.best_iteration)
    doubt.save_model(MODELS / "doubt.txt")

    def guess(source: Dataset, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return price.predict(source.x[rows]) + source.anchor[rows], np.exp(doubt.predict(source.x[rows]))

    known, known_doubt = guess(data, np.r_[data.valid, data.test])
    del data
    future, future_doubt = guess(*load_future())
    np.savez(MODELS / "boosting.npz", known=known, doubt=known_doubt, future=future, future_doubt=future_doubt)


if __name__ == "__main__":
    main()
