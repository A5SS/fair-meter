import json
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from clean import RAW, ROOT, SALES
from dataset import MODELS, RUNS
from evaluate import TABLES, TESTED
from future import AREAS, UNNAMED, grid
from names import CITIES, REGIONS, spellings

WEB = ROOT / "web" / "data"
HERO = ("الرياض", "النرجس")
PAIR = ("جده", "طيبه", 375, date(2026, 8, 9), date(2026, 8, 11))
USES = {"سكني": "home", "تجاري": "shop", "زراعي": "farm"}
QUARTER = pl.col("date").dt.truncate("1q")
SEEN = [0, 1, 5, 20, 50, 128]


def write(name: str, content: object) -> None:
    path = WEB / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def rounded(values, digits: int = 4) -> list[float]:
    return [round(float(v), digits) for v in values]


def label(quarter: date) -> str:
    return f"{quarter.year}-{(quarter.month - 1) // 3 + 1}"


def table(name: str, *columns: str) -> list[dict]:
    rows = pl.read_csv(TABLES / f"{name}.csv").select(columns)
    return rows.with_columns(pl.col(pl.Float64).round(6)).to_dicts()


def hero(sales: pl.DataFrame) -> dict:
    city, district = HERO
    here = (pl.col("city") == city) & (pl.col("district") == district) & (pl.col("use") == "سكني")
    known = sales.filter(here, pl.col("area").is_between(150, 1200)).sort("date")
    shown = known.gather_every(len(known) // 320).tail(320)
    rows = shown.select("date", "area", "meter").iter_rows()
    yearly = known.group_by(pl.col("date").dt.year()).agg(pl.col("meter").median()).sort("date")
    years = {str(year): round(meter) for year, meter in yearly.iter_rows()}
    return {"total": len(known), "years": years, "sales": [[label(d), round(a), round(m)] for d, a, m in rows]}


def similar_pairs(sales: pl.DataFrame) -> dict:
    keys = ["city", "district"]
    recent = sales.filter(
        pl.col("date") >= date(2025, 1, 1), pl.col("use") == "سكني", ~pl.col("district").is_in(UNNAMED)
    ).sort(*keys, "area", "date")
    after = [pl.col(name).shift(-1).over(keys).alias(f"next_{name}") for name in ("area", "date", "meter")]
    days = (pl.col("next_date") - pl.col("date")).dt.total_days().abs()
    pairs = recent.with_columns(after).filter(pl.col("next_area") <= pl.col("area") * 1.02, days <= 30)
    ratio = pairs.select(
        pl.max_horizontal("meter", "next_meter") / pl.min_horizontal("meter", "next_meter")
    ).to_series()
    edges = [1, 1.05, 1.1, 1.2, 1.5, 2, np.inf]
    counts, _ = np.histogram(ratio.to_numpy(), edges)
    city, district, area, first, second = PAIR
    here = (pl.col("city") == city) & (pl.col("district") == district) & (pl.col("area") == area)
    prices = [sales.filter(here, pl.col("date") == day)["meter"][0] for day in (first, second)]
    return {
        "pairs": len(pairs),
        "over_20": round(float((ratio > 1.2).mean()), 4),
        "over_50": round(float((ratio > 1.5).mean()), 4),
        "shares": rounded(counts / counts.sum()),
        "example": {"area": area, "dates": [str(first), str(second)], "meter": rounded(prices, 6)},
    }


def example() -> dict:
    saved = np.load(RUNS / "example.npz")
    details = json.loads((RUNS / "example.json").read_text())
    guess, reach = float(saved["blend"]), float(saved["reach"])
    columns = zip(saved["area"], saved["meter"], saved["age"], saved["weight"], strict=True)
    return details | {
        "past": [[round(float(a), 1), round(float(m)), int(d), round(float(w), 4)] for a, m, d, w in columns],
        "boosted": round(float(saved["boosted"])),
        "neural": round(float(saved["neural"])),
        "blend": round(guess),
        "range": [round(guess * np.exp(-reach)), round(guess * np.exp(reach))],
    }


def kept(tested: pl.DataFrame) -> list[list[float]]:
    error = np.abs(np.expm1((tested["blend"] - tested["truth"]).to_numpy()))
    ordered = error[np.argsort(tested["doubt"].to_numpy())]
    shares = np.arange(0.05, 1.01, 0.05)
    return [[round(float(s), 2), round(float(np.median(ordered[: int(len(ordered) * s)])), 4)] for s in shares]


def by_history(tested: pl.DataFrame) -> list[float]:
    error = np.abs(np.expm1((tested["blend"] - tested["truth"]).to_numpy()))
    place = np.digitize(tested["history"].to_numpy(), SEEN[1:])
    return rounded([np.median(error[place == i]) for i in range(len(SEEN))])


def learning() -> dict:
    trees = np.load(RUNS / "curve-lightgbm.npz")
    every = np.unique(np.r_[0:60:5, 60 : len(trees["valid"]) : 20, len(trees["valid"]) - 1])
    runs = np.stack([np.load(path)["history"] for path in sorted(RUNS.glob("attention-[0-9].npz"))])
    return {
        "rounds": (every + 1).tolist(),
        "trees": {part: rounded(trees[part][every]) for part in ("train", "valid")},
        "best": int(trees["valid"].argmin()) + 1,
        "network": {part: rounded(runs[:, :, i].mean(0)) for i, part in enumerate(("train", "valid"))},
        "seeds": len(runs),
    }


def attention() -> dict:
    saved = np.load(RUNS / "attention-profile.npz")
    return {name: rounded(saved[name], 2) for name in ("area", "age", "area_gaps", "ages")}


def market(sales: pl.DataFrame) -> dict:
    counts = sales.group_by(QUARTER.alias("quarter")).len().sort("quarter")
    return {"quarters": [label(q) for q in counts["quarter"]], "sales": counts["len"].to_list()}


def district_points(cities_as: dict, districts_as: dict) -> list[list]:
    areas = pl.read_parquet(RUNS / "districts.parquet").sort("sales", descending=True)
    names = areas["district_key"].str.split("|").list.last()
    rows = zip(names, areas["city"], areas["truth"].exp(), areas["blend"].exp(), areas["sales"], strict=True)
    return [[districts_as.get(d, d), cities_as[c], round(paid), round(guess), n] for d, c, paid, guess, n in rows]


def future(sales: pl.DataFrame, settings: dict) -> pl.DataFrame:
    boosted, neural = np.load(MODELS / "boosting.npz"), np.load(MODELS / "network.npz")
    share, doubt = settings["share"], boosted["future_doubt"]
    return grid(sales).with_columns(
        pl.Series("log_guess", share * boosted["future"] + (1 - share) * neural["future"]),
        pl.Series("reach", settings["stretch"] * doubt),
        pl.Series("tier", np.digitize(doubt, settings["limits"])),
    )


def write_cities(sales: pl.DataFrame, guesses: pl.DataFrame, cities_as: dict, districts_as: dict) -> list[dict]:
    history = {
        key: part.sort("quarter")
        for key, part in sales.filter(pl.col("date") >= date(2022, 1, 1))
        .group_by("region", "city", "district", "use", QUARTER.alias("quarter"))
        .agg(pl.len(), pl.col("meter").median())
        .partition_by("region", "city", "district", "use", as_dict=True)
        .items()
    }
    latest = (
        sales.sort("date", descending=True)
        .group_by("region", "city", "district", "use", maintain_order=True)
        .head(24)
        .partition_by("region", "city", "district", "use", as_dict=True)
    )
    index = []
    for number, ((region, city), part) in enumerate(
        sorted(guesses.partition_by("region", "city", as_dict=True).items())
    ):
        places = {}
        for (district, use), rows in sorted(part.partition_by("district", "use", as_dict=True).items()):
            rows, key = rows.sort("area"), (region, city, district, use)
            past, last = history[key], latest[key]
            places.setdefault(districts_as.get(district, district), {})[USES[use]] = {
                "meter": np.exp(rows["log_guess"]).round(0).to_list(),
                "low": np.exp(rows["log_guess"] - rows["reach"]).round(0).to_list(),
                "high": np.exp(rows["log_guess"] + rows["reach"]).round(0).to_list(),
                "tier": rows["tier"].to_list(),
                "history": [[label(q), round(m), n] for q, n, m in past.select("quarter", "len", "meter").iter_rows()],
                "sales": [
                    [f"{d:%Y-%m-%d}", round(a), round(m)]
                    for d, a, m in last.select("date", "area", "meter").iter_rows()
                ],
            }
        write(f"cities/{number}.json", places)
        arabic = cities_as.get(city, city)
        index.append(
            {
                "id": number,
                "region": REGIONS[region],
                "city": [arabic, CITIES[arabic]],
                "districts": sorted(places),
            }
        )
    return index


def home(sales: pl.DataFrame, cities_as: dict, districts_as: dict) -> dict:
    tested = pl.read_parquet(TESTED)
    errors = ("r2", "median_error", "within_10", "within_20", "within_30", "rows")
    regions = [{**row, "region": REGIONS[row["region"]]} for row in table("by_region", "region", *errors)]
    return {
        "raw": sum(max(path.read_bytes().count(b"\n") - 1, 0) for path in Path(RAW).glob("*.csv")),
        "sales": len(sales),
        "places": sales.select(pl.struct("region", "city", "district").n_unique()).item(),
        "test": len(tested),
        "hero": hero(sales),
        "problem": similar_pairs(sales),
        "example": example(),
        "district": table("district_level", "model", *errors),
        "points": district_points(cities_as, districts_as),
        "benchmark": table(
            "benchmark", "model", *errors, "median_error_low", "median_error_high", "r2_low", "r2_high", "cod", "prd"
        ),
        "seeds": table("seeds", "model", "measure", "mean", "std"),
        "rolling": table("rolling", "quarter", "model", "median_error", "r2", "rows"),
        "calibration": table("calibration", "promised", "held"),
        "tiers": table("by_tier", "tier", *errors),
        "kept": kept(tested),
        "ablation": table("ablation", "removed", "median_error", "mae_gap", "mae_gap_low", "mae_gap_high"),
        "size": table("training_size", "rows_used", "median_error"),
        "learning": learning(),
        "attention": attention(),
        "regions": sorted(regions, key=lambda row: row["median_error"]),
        "history": by_history(tested),
        "market": market(sales),
    }


def main() -> None:
    sales = pl.read_parquet(SALES)
    settings = json.loads((MODELS / "settings.json").read_text())
    cities_as, districts_as = spellings("city"), spellings("district")
    write("home.json", home(sales, cities_as, districts_as))
    index = write_cities(sales, future(sales, settings), cities_as, districts_as)
    write("cities.json", {"areas": AREAS, "cities": index})
    size = sum(path.stat().st_size for path in WEB.rglob("*.json")) / 1e6
    print(f"wrote {size:.1f} MB for {len(index)} cities")


if __name__ == "__main__":
    main()
