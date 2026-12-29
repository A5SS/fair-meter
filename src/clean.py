from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SALES = ROOT / "data" / "sales.parquet"

COLUMNS = {
    "المنطقة": "region",
    "المدينة": "city",
    "المدينة / الحي": "district",
    "الحي": "district",
    "الرقم المرجعي للصفقة": "reference",
    "رقم مرجعي": "reference",
    "تاريخ الصفقة ميلادي": "date",
    "التاريخ": "date",
    "تصنيف العقار": "use",
    "عدد العقارات": "properties",
    "السعر": "price",
    "السعر بالريال السعودي": "price",
    "المساحة": "area",
}
TIDY = ["region", "city", "district", "reference", "date", "use", "properties", "price", "area"]
USES = ["سكني", "تجاري", "زراعي"]

MIN_PRICE, MIN_AREA, MAX_AREA = 5_000, 20, 1_000_000
MIN_METER = {"سكني": 20.0, "تجاري": 20.0, "زراعي": 0.5}
MAX_METER = {"سكني": 40_000, "تجاري": 100_000, "زراعي": 5_000}


def normalise(column: str) -> pl.Expr:
    return (
        pl.col(column)
        .str.replace_all(r"[\u064B-\u0652\u0640]", "")
        .str.replace_all("[أإآ]", "ا")
        .str.replace_all("ى", "ي")
        .str.replace_all(r"ة", "ه")
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
    )


def number(column: str) -> pl.Expr:
    return pl.col(column).str.replace_all(",", "").str.strip_chars().cast(pl.Float64, strict=False)


def read(path: Path) -> pl.DataFrame:
    frame = pl.read_csv(path, infer_schema=False, truncate_ragged_lines=True)
    frame = frame.rename({name: name.strip().strip("\ufeff") for name in frame.columns})
    frame = frame.select([c for c in frame.columns if c in COLUMNS]).rename(COLUMNS, strict=False)
    return frame.select(TIDY)


def parse(frame: pl.DataFrame) -> pl.DataFrame:
    date = pl.col("date").str.strip_chars()
    district = normalise("district").str.split("/").list.last().str.strip_chars().str.replace(r"^حي ", "")
    return frame.with_columns(
        pl.coalesce(date.str.to_date("%Y/%m/%d", strict=False), date.str.to_date("%m/%d/%Y", strict=False)),
        normalise("region").str.replace(r"^منطقه ", "").str.replace(r"^المنطقه الشرقيه$", "الشرقيه"),
        normalise("city"),
        district.alias("district"),
        pl.col("use").str.strip_chars(),
        number("properties"),
        number("price"),
        number("area"),
    )


def keep_market_sales(frame: pl.DataFrame) -> pl.DataFrame:
    meter = pl.col("price") / pl.col("area")
    return (
        frame.filter(
            pl.col("use").is_in(USES),
            pl.col("properties") == 1,
            pl.col("date").is_not_null(),
            pl.col("price") >= MIN_PRICE,
            pl.col("area").is_between(MIN_AREA, MAX_AREA),
        )
        .with_columns(meter.alias("meter"))
        .filter(
            pl.col("meter") >= pl.col("use").replace_strict(MIN_METER, return_dtype=pl.Float64),
            pl.col("meter") <= pl.col("use").replace_strict(MAX_METER, return_dtype=pl.Float64),
        )
    )


def main() -> None:
    merged = pl.concat([read(path) for path in sorted(RAW.glob("*.csv"))]).unique()
    parsed = parse(merged)
    sales = keep_market_sales(parsed).sort("date", "reference")
    sales.write_parquet(SALES)
    quarters = sales.group_by(pl.col("date").dt.truncate("1q").alias("quarter")).len().sort("quarter")
    print(f"raw rows {len(merged):,}  kept {len(sales):,} ({len(sales) / len(merged):.1%})")
    print("  ".join(f"{q:%Y-%m}:{n}" for q, n in quarters.iter_rows()))


if __name__ == "__main__":
    main()
