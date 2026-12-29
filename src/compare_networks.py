import numpy as np
import torch

import network
from dataset import RUNS, VALID_START, between, load
from metrics import line, score

SEEDS = (7, 8, 9)
AREA_GAPS = np.array([0, 0.01, 0.03, 0.1, 0.2, 0.4, 0.8, 9])
AGES = np.array([0, 90, 180, 365, 730, 1460, 9999])


def attention_profile(model: network.ComparableAttention, inputs: network.Inputs, rows: np.ndarray) -> dict:
    totals = {"area": np.zeros((2, len(AREA_GAPS) - 1)), "age": np.zeros((2, len(AGES) - 1))}
    past, log_area = inputs.data.comparables, inputs.log_area
    model.eval()
    for i in range(0, len(rows), 4096):
        part = rows[i : i + 4096]
        codes, tabular, lags, known, _ = inputs.batch(part)
        with torch.no_grad():
            weight = model.weigh(*model.describe(codes, tabular, lags), known).mean(2).cpu().numpy()
        known = past.known[part]
        even = known / np.maximum(known.sum(1, keepdims=True), 1)
        gap = np.abs(past.area[part].astype(np.float32) - log_area[part][:, None])
        for name, value, edges in (("area", gap, AREA_GAPS), ("age", past.age[part], AGES)):
            place = np.digitize(value[known], edges[1:-1])
            for row, share in enumerate((weight, even)):
                totals[name][row] += np.bincount(place, share[known], minlength=len(edges) - 1)
    return {name: actual / even for name, (actual, even) in totals.items()}


def main() -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    data = load()
    inputs = network.Inputs(data)
    train = between(data.frame, network.START, VALID_START)
    runs = [(f"attention-{seed}", seed, "attention") for seed in SEEDS]
    runs += [("network-mean", 7, "mean"), ("network-tabular", 7, "none")]
    for name, seed, reading in runs:
        model, history = network.fit(data, inputs, train, seed=seed, reading=reading)
        guess = network.predict(model, inputs, data.test)
        np.savez(RUNS / f"{name}.npz", guess=guess, rows=data.test, history=history)
        print(line(name, score(data.y[data.test], guess)), flush=True)
        if name == "attention-7":
            some = np.random.default_rng(7).choice(data.test, 20_000, replace=False)
            np.savez(
                RUNS / "attention-profile.npz", **attention_profile(model, inputs, some), area_gaps=AREA_GAPS, ages=AGES
            )


if __name__ == "__main__":
    main()
