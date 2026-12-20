from pathlib import Path

import pandas as pd


CSV_OPTIONS = {"sep": ";", "decimal": ",", "encoding": "utf-8"}
MONTH_NUMBERS = {
    "январь": 1,
    "февраль": 2,
    "март": 3,
    "апрель": 4,
    "май": 5,
    "июнь": 6,
    "июль": 7,
    "август": 8,
    "сентябрь": 9,
    "октябрь": 10,
    "ноябрь": 11,
    "декабрь": 12,
}
source = Path("outputs/autokz2019_standardized.csv")
target = Path("outputs/autokz2019_numeric_dates.csv")
sales = pd.read_csv(source, **CSV_OPTIONS, float_precision="round_trip")
original = sales.copy()

sales["quantity"] = pd.to_numeric(sales["quantity"], errors="raise").astype("Int64")
for column in ["unit_price_usd", "sales_amount_usd"]:
    sales[column] = pd.to_numeric(sales[column], errors="raise").astype("float64")

known_quantity = sales["quantity"].notna()
expected_amount = sales.loc[known_quantity, "quantity"] * sales.loc[known_quantity, "unit_price_usd"]
amount_difference = sales.loc[known_quantity, "sales_amount_usd"] - expected_amount
assert amount_difference.abs().le(0.01).all()
assert sales["unit_price_usd"].gt(0).all()
assert sales.loc[~known_quantity, "sales_amount_usd"].eq(0).all()

month_numbers = sales["sale_month"].str.strip().str.casefold().map(MONTH_NUMBERS)
if month_numbers.isna().any():
    bad_months = sales.loc[month_numbers.isna(), "sale_month"].unique().tolist()
    raise ValueError(f"Unknown sale months: {bad_months}")
month_starts = pd.to_datetime({
    "year": sales["sale_year"],
    "month": month_numbers,
    "day": 1,
})
sales.insert(0, "sale_date", month_starts + pd.offsets.MonthEnd(0))
sales = sales.drop(columns=["sale_year", "sale_month"])

assert sales["sale_date"].notna().all()
assert sales["sale_date"].dt.is_month_end.all()
assert sales["sale_date"].dt.month.eq(month_numbers).all()
assert sales["sale_date"].dt.year.eq(original["sale_year"]).all()
assert len(sales) == len(original)
assert sales["quantity"].sum() == original["quantity"].sum()
assert sales["quantity"].isna().equals(original["quantity"].isna())
pd.testing.assert_series_equal(sales["unit_price_usd"], original["unit_price_usd"])
pd.testing.assert_series_equal(sales["sales_amount_usd"], original["sales_amount_usd"])

sales.to_csv(target, **CSV_OPTIONS, index=False, date_format="%Y-%m-%d", lineterminator="\n")
verified = pd.read_csv(
    target, **CSV_OPTIONS, float_precision="round_trip",
    dtype={"quantity": "Int64"}, parse_dates=["sale_date"],
)
pd.testing.assert_frame_equal(verified, sales)
print("Verified:", target, sales.shape)
print(sales[["sale_date", "quantity", "unit_price_usd", "sales_amount_usd"]].dtypes.to_string())
print("dates:", sales["sale_date"].sort_values().dt.strftime("%Y-%m-%d").unique().tolist())
print("max amount difference:", round(amount_difference.abs().max(), 6))
print("quantity net:", sales["quantity"].sum())
print("sales rows with quantity >= 20:", sales["quantity"].ge(20).sum())
