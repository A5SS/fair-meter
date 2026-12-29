import numpy as np


def score(log_true: np.ndarray, log_predicted: np.ndarray) -> dict[str, float]:
    error = np.abs(np.expm1(log_predicted - log_true))
    residual = ((log_true - log_predicted) ** 2).sum()
    return {
        "r2": float(1 - residual / ((log_true - log_true.mean()) ** 2).sum()),
        "median_error": float(np.median(error)),
        "within_10": float((error <= 0.10).mean()),
        "within_20": float((error <= 0.20).mean()),
        "within_30": float((error <= 0.30).mean()),
        "rows": len(log_true),
    }


def full_score(log_true: np.ndarray, log_predicted: np.ndarray) -> dict[str, float]:
    paid, guess = np.exp(log_true), np.exp(log_predicted)
    ratio = guess / paid
    middle = np.median(ratio)
    return score(log_true, log_predicted) | {
        "rmse_log": float(np.sqrt(((log_predicted - log_true) ** 2).mean())),
        "mae_log": float(np.abs(log_predicted - log_true).mean()),
        "median_ratio": float(middle),
        "cod": float(100 * np.abs(ratio - middle).mean() / middle),
        "prd": float(ratio.mean() / (guess.sum() / paid.sum())),
    }


class ClusterBootstrap:
    def __init__(self, clusters: np.ndarray, rounds: int = 1000, seed: int = 7):
        _, self.member = np.unique(clusters, return_inverse=True)
        count = self.member.max() + 1
        self.draws = np.random.default_rng(seed).multinomial(count, np.full(count, 1 / count), rounds)

    def interval(self, statistic) -> tuple[float, float]:
        values = [statistic(draw[self.member].astype(np.float64)) for draw in self.draws]
        return tuple(np.quantile(values, [0.025, 0.975]).tolist())


def weighted_median(values: np.ndarray):
    order = np.argsort(values)
    ordered = values[order]

    def statistic(weight: np.ndarray) -> float:
        reached = np.cumsum(weight[order])
        return ordered[np.searchsorted(reached, reached[-1] / 2)]

    return statistic


def weighted_r2(log_true: np.ndarray, log_predicted: np.ndarray):
    def statistic(weight: np.ndarray) -> float:
        middle = np.average(log_true, weights=weight)
        return 1 - (weight @ (log_true - log_predicted) ** 2) / (weight @ (log_true - middle) ** 2)

    return statistic


def line(name: str, result: dict[str, float]) -> str:
    within = " ".join(f"{result[f'within_{limit}']:.1%}" for limit in (10, 20, 30))
    return (
        f"{name:<26} R2 {result['r2']:.3f}  median error {result['median_error']:.1%}  "
        f"within 10/20/30%: {within}  n={result['rows']:,}"
    )
