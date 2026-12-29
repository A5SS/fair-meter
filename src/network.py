from datetime import date

import numpy as np
import torch
from torch import nn

from dataset import MODELS, VALID_START, Dataset, between, load
from features import CATEGORIES, encode
from future import load_future

START = date(2022, 1, 1)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
WIDTHS = {"region": 4, "city": 6, "district_key": 8, "use": 3}
HIDDEN = 64
UNSEEN = {"day", "month"}


class ComparableAttention(nn.Module):
    def __init__(self, sizes: list[int], tabular: int, reading: str = "attention"):
        super().__init__()
        self.reading = reading
        self.embed = nn.ModuleList(nn.Embedding(n, w) for n, w in zip(sizes, WIDTHS.values(), strict=True))
        self.forget = nn.Dropout(0.3)
        context = sum(WIDTHS.values()) + tabular
        self.context = nn.Sequential(nn.Linear(context, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN), nn.GELU())
        self.lag = nn.Sequential(nn.Linear(5, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN), nn.GELU())
        self.score = nn.Sequential(nn.Linear(2 * HIDDEN, 64), nn.GELU(), nn.Linear(64, 4))
        self.head = nn.Sequential(
            nn.Linear(HIDDEN + 4 * HIDDEN + 4, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 5),
        )

    def weigh(self, context, lag, known):
        pair = torch.cat([lag, context[:, None].expand(-1, lag.shape[1], -1)], 2)
        score = self.score(pair)
        if self.reading == "mean":
            score = torch.zeros_like(score)
        weight = score.masked_fill(~known[:, :, None], -1e4).softmax(1) * known[:, :, None]
        return torch.zeros_like(weight) if self.reading == "none" else weight

    def describe(self, codes, tabular, lags):
        embedded = self.forget(torch.cat([layer(codes[:, i]) for i, layer in enumerate(self.embed)], 1))
        return self.context(torch.cat([embedded, tabular], 1)), self.lag(lags)

    def forward(self, codes, tabular, lags, known, anchor):
        context, lag = self.describe(codes, tabular, lags)
        weight = self.weigh(context, lag, known)
        prices = (weight * lags[:, :, :1]).sum(1)
        summary = torch.einsum("blh,blk->bkh", weight, lag).flatten(1)
        out = self.head(torch.cat([context, summary, prices], 1))
        blended = (out[:, :4].softmax(1) * prices).sum(1)
        return anchor + blended + out[:, 4]


class Inputs:
    def __init__(self, data: Dataset):
        self.codes, vocabulary = encode(data.frame)
        self.sizes = [len(v) for v in vocabulary.values()]
        self.data = data
        self.numeric = [i for i, n in enumerate(data.names) if n not in CATEGORIES and n not in UNSEEN]
        sample = data.x[data.train[::5]][:, self.numeric]
        self.mean, self.spread = np.nanmean(sample, 0), np.nanstd(sample, 0) + 1e-6
        self.log_area = data.frame["log_area"].to_numpy()

    def batch(self, rows: np.ndarray) -> list[torch.Tensor]:
        past, anchor = self.data.comparables, self.data.anchor[rows]
        known = past.known[rows]
        gap = past.area[rows].astype(np.float32) - self.log_area[rows][:, None]
        price = past.meter[rows].astype(np.float32) - anchor[:, None]
        age = np.log1p(past.age[rows].astype(np.float32)) / 7
        lags = np.stack([price, gap, np.abs(gap), age, np.exp(-np.abs(gap) / 0.05)], 2) * known[:, :, None]
        tabular = (self.data.x[rows][:, self.numeric] - self.mean) / self.spread
        tabular = np.nan_to_num(tabular).clip(-6, 6).astype(np.float32)
        parts = (self.codes[rows].astype(np.int64), tabular, lags.astype(np.float32), known, anchor)
        return [torch.from_numpy(part).to(DEVICE) for part in parts]


def predict(model: nn.Module, inputs: Inputs, rows: np.ndarray, size: int = 8192) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        parts = [model(*inputs.batch(rows[i : i + size])).cpu() for i in range(0, len(rows), size)]
    return torch.cat(parts).numpy()


def fit(
    data: Dataset,
    inputs: Inputs,
    train: np.ndarray,
    epochs: int = 6,
    size: int = 4096,
    seed: int = 7,
    reading: str = "attention",
) -> tuple[nn.Module, list[tuple[float, float]]]:
    torch.manual_seed(seed)
    shuffle = np.random.default_rng(seed)
    model = ComparableAttention(inputs.sizes, len(inputs.numeric), reading).to(DEVICE)
    optimiser = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=5e-2)
    steps = epochs * (len(train) // size)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 2e-3, total_steps=steps + 1, pct_start=0.15)
    best, best_state, history = np.inf, None, []
    for epoch in range(epochs):
        model.train()
        seen = torch.zeros((), device=DEVICE)
        order = shuffle.permutation(train)
        for i in range(len(order) // size):
            rows = order[i * size : (i + 1) * size]
            guess, truth = model(*inputs.batch(rows)), torch.from_numpy(data.y[rows]).to(DEVICE)
            loss = nn.functional.smooth_l1_loss(guess, truth, beta=0.1)
            seen += (guess.detach() - truth).abs().mean()
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
        error = float(np.abs(predict(model, inputs, data.valid) - data.y[data.valid]).mean())
        history.append((float(seen) / (len(order) // size), error))
        print(f"epoch {epoch + 1}: validation error {error:.4f}", flush=True)
        if error < best:
            best, best_state = error, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, history


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    data = load()
    inputs = Inputs(data)
    model, history = fit(data, inputs, between(data.frame, START, VALID_START))
    torch.save(model.state_dict(), MODELS / "network.pt")
    known = predict(model, inputs, np.r_[data.valid, data.test])
    del data, inputs
    coming, rows = load_future()
    np.savez(MODELS / "network.npz", known=known, future=predict(model, Inputs(coming), rows), history=history)


if __name__ == "__main__":
    main()
