import json

import numpy as np
import polars as pl
import torch

import network
from blend import PREDICTIONS
from dataset import MODELS, RUNS, load

PLACE = ("جده", "الفيحاء", "سكني")


def choose(data, saved, limit: float) -> int:
    test = data.frame[data.test]
    error = np.abs(np.expm1(saved["blend"] - data.y[data.test]))
    sure = saved["doubt"] <= limit
    typical = np.median(error[sure])
    here = (pl.col("city") == PLACE[0]) & (pl.col("district") == PLACE[1]) & (pl.col("use") == PLACE[2])
    inside = test.select(here).to_series().to_numpy() & sure
    known = data.comparables.known[data.test].all(1)
    distance = np.where(inside & known, np.abs(error - typical), np.inf)
    return int(distance.argmin())


def main() -> None:
    data = load()
    saved = np.load(PREDICTIONS)
    settings = json.loads((MODELS / "settings.json").read_text())
    at = choose(data, saved, settings["limits"][0])
    row = data.test[[at]]
    inputs = network.Inputs(data)
    model = network.ComparableAttention(inputs.sizes, len(inputs.numeric)).to(network.DEVICE)
    model.load_state_dict(torch.load(MODELS / "network.pt", map_location=network.DEVICE))
    model.eval()
    codes, tabular, lags, known, _ = inputs.batch(row)
    with torch.no_grad():
        weight = model.weigh(*model.describe(codes, tabular, lags), known).mean(2).cpu().numpy()[0]
    past, sale = data.comparables, data.frame[row]
    np.savez(
        RUNS / "example.npz",
        area=np.exp(past.area[row[0]].astype(float)),
        meter=np.exp(past.meter[row[0]].astype(float)),
        age=past.age[row[0]],
        weight=weight,
        boosted=np.exp(saved["boosted"][at]),
        neural=np.exp(saved["neural"][at]),
        blend=np.exp(saved["blend"][at]),
        reach=settings["stretch"] * saved["doubt"][at],
    )
    details = {"date": str(sale["date"][0]), "area": sale["area"][0], "paid": sale["meter"][0]}
    (RUNS / "example.json").write_text(json.dumps(details))
    print(details, np.exp(saved["blend"][at]), np.sort(weight)[::-1][:6])


if __name__ == "__main__":
    main()
