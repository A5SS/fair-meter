import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, PercentFormatter
from scipy import stats

from clean import ROOT, SALES
from dataset import RUNS, TEST_START, VALID_START
from evaluate import TABLES, TESTED
from names import REGIONS

FIGURES = ROOT / "reports" / "figures"
MAIN, WARM, RED, GREEN, QUIET, INK = "#0d5c73", "#b98000", "#a3201d", "#2f9e6e", "#a9bcc2", "#1b2a30"
SHADES = LinearSegmentedColormap.from_list("land", ["#e6eef0", MAIN, "#062b36"])
USES = {"سكني": ("Residential", WARM), "تجاري": ("Commercial", RED), "زراعي": ("Agricultural", GREEN)}
GROUPS = {
    "district-sales": "District sales",
    "city-sales": "City sales",
    "place-names": "Place names",
    "area": "Area",
    "time": "Time",
    "use": "Land use",
    "anchor": "Anchor price",
}
STYLE = {
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#8a9aa0",
    "axes.labelcolor": INK,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e3e9ea",
    "grid.linewidth": 0.7,
    "text.color": INK,
    "xtick.color": "#46565d",
    "ytick.color": "#46565d",
    "legend.frameon": False,
    "savefig.dpi": 220,
    "figure.constrained_layout.use": True,
    "pdf.fonttype": 42,
}
PERCENT = PercentFormatter(1, decimals=0)
MONEY = FuncFormatter(lambda value, _: f"{value:,.0f}")


def read(name: str) -> pl.DataFrame:
    return pl.read_csv(TABLES / f"{name}.csv")


def save(figure: plt.Figure, name: str) -> None:
    for kind in ("png", "pdf"):
        figure.savefig(FIGURES / f"{name}.{kind}")
    plt.close(figure)


def error_of(tested: pl.DataFrame) -> np.ndarray:
    return np.abs(np.expm1(tested["blend"].to_numpy() - tested["truth"].to_numpy()))


def data_overview() -> None:
    sales = pl.read_parquet(SALES, columns=["date", "use", "meter"])
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4))
    edges = np.logspace(0, np.log10(40_000), 60)
    for use, (name, color) in USES.items():
        values = sales.filter(pl.col("use") == use)["meter"].to_numpy()
        weight = np.full(len(values), 1 / len(values))
        left.hist(
            values, edges, weights=weight, histtype="step", color=color, lw=1.6, label=f"{name} ({len(values):,})"
        )
    left.set(xscale="log", xlabel="Price per m² (SAR, log scale)", ylabel="Share of sales", title="Target distribution")
    left.yaxis.set_major_formatter(PERCENT)
    left.legend(loc="upper left", fontsize=8)
    quarters = sales.group_by(pl.col("date").dt.truncate("1q")).len().sort("date")
    start = quarters["date"].to_numpy()
    kind = np.where(start >= np.datetime64(TEST_START), 2, np.where(start >= np.datetime64(VALID_START), 1, 0))
    for part, (name, color) in enumerate((("Training", QUIET), ("Validation", WARM), ("Test", MAIN))):
        inside = kind == part
        right.bar(start[inside], quarters["len"].to_numpy()[inside], 75, align="edge", color=color, label=name)
    right.set(title="Sales per quarter and time split", ylabel="Sales")
    right.yaxis.set_major_formatter(MONEY)
    right.legend(ncols=3, loc="upper right", fontsize=8)
    right.set_ylim(0, quarters["len"].max() * 1.2)
    right.grid(axis="x", visible=False)
    save(figure, "01-data")


def benchmark() -> None:
    table = read("benchmark")
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    place = np.arange(len(table))[::-1]
    names = {"median_error": "Median absolute percentage error ↓", "r2": "R² ↑"}
    for axis, (measure, title) in zip(axes, names.items(), strict=True):
        value, low, high = (table[c].to_numpy() for c in (measure, f"{measure}_low", f"{measure}_high"))
        colors = [MAIN if name == "Final blend" else "#7d939b" for name in table["model"]]
        axis.hlines(place, low, high, colors=colors, lw=2)
        axis.scatter(value, place, c=colors, s=34, zorder=3)
        for x, y in zip(value, place, strict=True):
            text = f"{x:.1%}" if measure == "median_error" else f"{x:.3f}"
            axis.annotate(text, (x, y), (0, 6), textcoords="offset points", ha="center", fontsize=7.5)
        axis.set_title(title)
        axis.margins(y=0.08)
    axes[0].set_yticks(place, table["model"])
    axes[0].xaxis.set_major_formatter(PERCENT)
    save(figure, "02-benchmark")


def learning_curves() -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4))
    trees = np.load(RUNS / "curve-lightgbm.npz")
    for part, color in (("train", QUIET), ("valid", MAIN)):
        left.plot(np.arange(1, len(trees[part]) + 1), trees[part], color=color, lw=1.8, label=part.title())
    best = int(trees["valid"].argmin())
    left.axvline(best + 1, color=INK, lw=0.9, ls="--")
    left.annotate(
        f"best round {best + 1}",
        (best + 1, trees["train"].max()),
        (-5, -8),
        textcoords="offset points",
        ha="right",
        fontsize=8,
    )
    left.set(title="LightGBM", xlabel="Boosting round", ylabel="Mean absolute error (log price)")
    runs = [np.load(path)["history"] for path in sorted(RUNS.glob("attention-[0-9].npz"))]
    for i, run in enumerate(runs):
        epochs = np.arange(1, len(run) + 1)
        right.plot(epochs, run[:, 0], color=QUIET, lw=1.6, marker="o", ms=3, label=None if i else "Train (dropout on)")
        right.plot(epochs, run[:, 1], color=MAIN, lw=1.6, marker="o", ms=3, label=None if i else "Valid")
    right.set(title=f"Attention network, {len(runs)} seeds", xlabel="Epoch")
    left.legend()
    right.legend()
    save(figure, "03-learning-curves")


def training_size() -> None:
    table = read("training_size")
    figure, axis = plt.subplots(figsize=(4.8, 3.3))
    axis.plot(table["rows_used"], table["mae_log"], color=MAIN, marker="o", lw=1.8)
    axis.set(
        xscale="log",
        xlabel="Training sales (log scale)",
        ylabel="Test mean absolute error (log price)",
        title="Effect of training size",
    )
    axis.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:,.0f}K"))
    save(figure, "04-training-size")


def ablation() -> None:
    table = read("ablation").reverse()
    figure, axis = plt.subplots(figsize=(6.2, 3.3))
    place = np.arange(len(table))
    gap = table["mae_gap"].to_numpy()
    reach = np.abs(np.stack([gap - table["mae_gap_low"].to_numpy(), table["mae_gap_high"].to_numpy() - gap]))
    axis.barh(place, gap, 0.55, color=MAIN, xerr=reach, error_kw={"ecolor": INK, "lw": 1, "capsize": 2.5})
    axis.axvline(0, color=INK, lw=0.8)
    axis.set_yticks(place, [f"without {GROUPS[name].lower()}" for name in table["removed"]])
    axis.set(
        xlabel="Added test error (mean absolute error, log price)",
        title="Ablation: retrained without each feature group",
    )
    axis.grid(axis="y", visible=False)
    save(figure, "05-ablation")


def rolling() -> None:
    table = read("rolling")
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    colors = {"District median": QUIET, "Weighted comparables": WARM, "LightGBM": MAIN}
    for axis, measure, title in ((axes[0], "median_error", "Median absolute percentage error"), (axes[1], "r2", "R²")):
        for name, color in colors.items():
            part = table.filter(pl.col("model") == name)
            axis.plot(part["quarter"], part[measure], color=color, marker="o", ms=4, lw=1.8, label=name)
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=60)
    axes[0].yaxis.set_major_formatter(PERCENT)
    axes[0].legend(fontsize=8)
    figure.suptitle("Rolling-origin evaluation: each quarter predicted from the quarters before it", fontsize=10)
    save(figure, "06-rolling-origin")


def diagonal(axis: plt.Axes, low: float, high: float) -> None:
    axis.plot([low, high], [low, high], color=INK, lw=1, ls="--")
    axis.set(
        xscale="log",
        yscale="log",
        xlim=(low, high),
        ylim=(low, high),
        xlabel="Paid (SAR/m²)",
        ylabel="Predicted (SAR/m²)",
    )
    axis.xaxis.set_major_formatter(MONEY)
    axis.yaxis.set_major_formatter(MONEY)
    axis.set_aspect("equal")


def predicted_paid(tested: pl.DataFrame) -> None:
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 4.4))
    paid, guess = np.exp(tested["truth"].to_numpy()), np.exp(tested["blend"].to_numpy())
    mesh = left.hexbin(paid, guess, gridsize=70, xscale="log", yscale="log", bins="log", mincnt=1, cmap=SHADES, lw=0)
    figure.colorbar(mesh, ax=left, shrink=0.75, label="Sales")
    diagonal(left, 1, 40_000)
    left.set_title(f"All test sales (n={len(tested):,})")
    areas = pl.read_parquet(RUNS / "districts.parquet")
    size = areas["sales"].to_numpy() * 0.5
    right.scatter(
        np.exp(areas["truth"]), np.exp(areas["blend"]), s=size, color=WARM, alpha=0.6, edgecolor="white", lw=0.5
    )
    diagonal(right, 15, 15_000)
    right.set_title(f"District medians, homes (n={len(areas)})")
    save(figure, "07-predicted-vs-paid")


def residuals(tested: pl.DataFrame) -> None:
    gap = tested["blend"].to_numpy() - tested["truth"].to_numpy()
    figure, axes = plt.subplots(2, 2, figsize=(9, 6.4))
    first, second, third, fourth = axes.ravel()
    first.hist(gap, np.linspace(-3, 3, 121), color=MAIN, density=True)
    span = np.linspace(-3, 3, 300)
    first.plot(span, stats.norm.pdf(span, gap.mean(), gap.std()), color=RED, lw=1.4, label="Normal")
    first.plot(span, stats.laplace.pdf(span, *stats.laplace.fit(gap)), color=WARM, lw=1.4, label="Laplace")
    first.set(
        title=f"Residuals: median {np.median(gap):+.3f}, mean {gap.mean():+.3f}",
        xlabel="Predicted − paid (log price)",
        ylabel="Density",
    )
    first.legend()
    ordered = np.sort((gap - gap.mean()) / gap.std())
    theory = stats.norm.ppf((np.arange(len(ordered)) + 0.5) / len(ordered))
    second.plot([-4.5, 4.5], [-4.5, 4.5], color=INK, lw=1, ls="--")
    second.plot(theory, ordered, color=MAIN, lw=2)
    second.set(title="Normal Q–Q plot", xlabel="Theoretical quantile", ylabel="Standardised residual")
    for axis, column, name in ((third, "blend", "predicted"), (fourth, "truth", "paid")):
        value = tested[column].to_numpy()
        edges = np.quantile(value, np.linspace(0, 1, 21))
        place = np.digitize(value, edges[1:-1])
        low, middle, high = (np.array([np.quantile(gap[place == i], q) for i in range(20)]) for q in (0.25, 0.5, 0.75))
        center = np.exp([np.median(value[place == i]) for i in range(20)])
        axis.fill_between(center, low, high, color=MAIN, alpha=0.2, lw=0, label="Middle half")
        axis.plot(center, middle, color=MAIN, marker="o", ms=3.5, lw=1.6, label="Median")
        axis.axhline(0, color=INK, lw=0.9, ls="--")
        axis.set(
            xscale="log",
            title=f"Residual by {name} price",
            xlabel=f"{name.title()} (SAR/m²)",
            ylabel="Residual (log price)",
        )
        axis.xaxis.set_major_formatter(MONEY)
    third.legend()
    save(figure, "08-residuals")


def reliability(tested: pl.DataFrame) -> None:
    table, error = read("calibration"), error_of(tested)
    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(10.5, 3.5))
    left.plot([0, 1], [0, 1], color=INK, lw=1, ls="--")
    left.plot(table["promised"], table["held"], color=MAIN, marker="o", ms=4)
    left.set(title="Coverage of price ranges", xlabel="Promised coverage", ylabel="Share of test prices inside")
    doubt, miss = tested["doubt"].to_numpy(), np.abs(tested["blend"].to_numpy() - tested["truth"].to_numpy())
    place = np.digitize(doubt, np.quantile(doubt, np.linspace(0, 1, 11))[1:-1])
    expected, actual = (np.array([np.median(v[place == i]) for i in range(10)]) for v in (doubt, miss))
    middle.plot([0, expected.max()], [0, expected.max()], color=INK, lw=1, ls="--")
    middle.plot(expected, actual, color=MAIN, marker="o", ms=4)
    middle.set(
        title="Expected vs actual error", xlabel="Error expected in advance (log)", ylabel="Median actual error (log)"
    )
    kept = np.linspace(0.05, 1, 39)
    order = error[np.argsort(doubt)]
    right.plot(kept, [np.median(order[: int(len(order) * share)]) for share in kept], color=MAIN, lw=2)
    right.set(title="Error when keeping the most certain", xlabel="Share of sales kept", ylabel="Median error")
    for axis in (left, right):
        axis.xaxis.set_major_formatter(PERCENT)
        axis.yaxis.set_major_formatter(PERCENT)
    right.set_ylim(0)
    save(figure, "09-reliability")


def importance() -> None:
    table = read("permutation_importance").reverse()
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4.6), width_ratios=(1, 1.3))
    left.barh([GROUPS[name] for name in table["group"]], table["added_mae"], 0.55, color=MAIN, xerr=table["std"])
    left.set(title="Permutation importance by group", xlabel="Added error when shuffled (log price)")
    left.grid(axis="y", visible=False)
    saved = np.load(RUNS / "shap.npz")
    top = np.argsort(np.abs(saved["values"]).mean(0))[::-1][:12]
    jitter = np.random.default_rng(7).uniform(-0.28, 0.28, len(saved["values"]))
    for row, column in enumerate(top):
        rank = stats.rankdata(np.nan_to_num(saved["x"][:, column])) / len(jitter)
        dots = right.scatter(
            saved["values"][:, column], 11 - row + jitter, c=rank, cmap="cividis", s=2.5, lw=0, rasterized=True
        )
    right.set_yticks(range(12), saved["names"][top][::-1])
    right.axvline(0, color=INK, lw=0.8)
    right.set(title="SHAP values, 12 strongest features", xlabel="Effect on prediction (log price, relative to anchor)")
    right.grid(axis="y", visible=False)
    bar = figure.colorbar(dots, ax=right, ticks=[0.02, 0.98], shrink=0.6)
    bar.ax.set_yticklabels(["low", "high"])
    bar.set_label("Feature value")
    save(figure, "10-importance")


def slices(tested: pl.DataFrame) -> None:
    figure, (left, middle, right) = plt.subplots(1, 3, figsize=(11, 4), width_ratios=(1.4, 0.8, 1.2))
    table = read("by_region").sort("median_error", descending=True)
    names = [f"{REGIONS[r][1]} ({n:,})" for r, n in table.select("region", "rows").iter_rows()]
    left.barh(names, table["median_error"], 0.6, color=MAIN)
    left.set_title("Median error by region (sales)")
    left.xaxis.set_major_formatter(PERCENT)
    left.grid(axis="y", visible=False)
    table = read("by_use").sort("median_error")
    middle.bar(
        [USES[u][0] for u in table["use"]], table["median_error"], 0.55, color=[USES[u][1] for u in table["use"]]
    )
    middle.set_title("By land use")
    middle.tick_params(axis="x", labelsize=7.5)
    history, error = tested["history"].to_numpy(), error_of(tested)
    edges = [0, 1, 5, 20, 50, 128, np.inf]
    labels = ["0", "1–4", "5–19", "20–49", "50–127", "128+"]
    place = np.digitize(history, edges[1:-1])
    right.plot(labels, [np.median(error[place == i]) for i in range(6)], color=MAIN, marker="o", lw=1.8)
    right.set(title="By past sales in the district", xlabel="Past sales available (128 at most)")
    for axis in (middle, right):
        axis.yaxis.set_major_formatter(PERCENT)
        axis.set_ylim(0)
        axis.grid(axis="x", visible=False)
    save(figure, "11-error-slices")


def attention() -> None:
    saved = np.load(RUNS / "attention-profile.npz")
    gaps, days = saved["area_gaps"], saved["ages"]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    area = [f"{a:.0%}–{b:.0%}" for a, b in zip(gaps[:-2], gaps[1:-1], strict=True)] + [f">{gaps[-2]:.0%}"]
    ages = [f"{a:.0f}–{b:.0f}" for a, b in zip(days[:-2], days[1:-1], strict=True)] + [f">{days[-2]:.0f}"]
    for axis, key, labels, name in (
        (axes[0], "area", area, "Difference in area (log)"),
        (axes[1], "age", ages, "Age of past sale (days)"),
    ):
        axis.bar(labels, saved[key], 0.6, color=MAIN)
        axis.axhline(1, color=INK, lw=0.9, ls="--")
        axis.set_xlabel(name)
        axis.tick_params(axis="x", labelsize=7.5)
        axis.grid(axis="x", visible=False)
    axes[0].set_ylabel("Attention relative to an even split")
    figure.suptitle("What the network attends to among the last 48 sales", fontsize=10)
    save(figure, "12-attention")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(STYLE)
    tested = pl.read_parquet(TESTED)
    for draw in (data_overview, benchmark, learning_curves, training_size, ablation, rolling, importance, attention):
        draw()
    for draw in (predicted_paid, residuals, reliability, slices):
        draw(tested)
    print(f"drew {len(list(FIGURES.glob('*.png')))} figures")


if __name__ == "__main__":
    main()
