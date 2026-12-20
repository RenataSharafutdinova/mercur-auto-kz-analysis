from pathlib import Path

import pandas as pd


CSV_OPTIONS = {"sep": ";", "decimal": ",", "encoding": "utf-8"}
CATEGORY_COLUMNS = ["fuel_type", "transmission", "drive_type", "segment_2013", "class_2013"]
AUTO = "Автомат"
MANUAL = "Механика"
LETTERS = str.maketrans({"А": "A", "М": "M", "Т": "T"})
AUTOMATIC_PATTERN = (
    r"(?:\d{1,2})?(?:AT|A|AКПП?)|"
    r"CVT(?:\([^)]*\))?|AMT|(?:\d{1,2})?(?:DSG|DCT)|[79]G-TRONIC|"
    r"TIPTRONIC|STEPTRONIC|PDK|S-TRONIC|POWERSHIFTS6|"
    r"\dAКПП(?:TIPTRONICS|\(PDK\)|PDK)|8-СTУПAКПП"
)
MANUAL_PATTERN = r"(?:\d{1,2})?(?:MT|M|MКПП?)|MЕХ\."
INVALID_LABELS = {"4WD", "ПЕРЕДНИЙ", "TDI", "#НД", "0"}

source = Path("outputs/autokz2019_companies_engines.csv")
csv_target = Path("outputs/autokz2019_typed.csv")
parquet_target = Path("outputs/autokz2019_typed.parquet")
sales = pd.read_csv(
    source, **CSV_OPTIONS, float_precision="round_trip",
    dtype={"quantity": "Int64"}, parse_dates=["sale_date"],
)
cleaned = sales.copy()

for column in ["region", "province"]:
    cleaned[column] = (
        sales[column].str.replace(r"\s+", " ", regex=True).str.strip().str.title()
        .str.replace(r"^Г\.\s*", "г. ", regex=True)
    )

labels = (
    sales["transmission"].astype("string").str.upper().str.translate(LETTERS)
    .str.replace(r"[\s/]+", "", regex=True)
)
invalid = labels.isin(INVALID_LABELS)
automatics = labels.str.fullmatch(AUTOMATIC_PATTERN, na=False)
manuals = labels.str.fullmatch(MANUAL_PATTERN, na=False)
# The abbreviated "8" refers to Cayenne automatics. An EV reducer requires no manual gear selection.
cayenne = labels.eq("8").fillna(False) & sales["brand"].eq("Porsche") & sales["model"].eq("Cayenne")
ev_reducer = labels.eq("РЕДУКTОР").fillna(False) & sales["fuel_type"].eq("E")
unmapped = labels.notna() & ~(invalid | automatics | manuals | cayenne | ev_reducer)
if unmapped.any():
    raise ValueError(f"Unmapped transmission labels: {labels.loc[unmapped].unique().tolist()}")
transmission = pd.Series(pd.NA, index=sales.index, dtype="string")
transmission.loc[automatics | cayenne | ev_reducer] = AUTO
transmission.loc[manuals] = MANUAL

# In the affected Renault rows, the original displacement field contains the transmission label.
original = pd.read_csv(
    "outputs/autokz2019.csv", **CSV_OPTIONS, float_precision="round_trip", low_memory=False,
).drop_duplicates().reset_index(drop=True)
alignment = {
    "Бренд": "brand", "Модель": "model", "Количество": "quantity",
    "Цена, USD": "unit_price_usd", "Продажа, USD": "sales_amount_usd",
    "Коробка передач": "transmission",
}
pd.testing.assert_frame_equal(
    original[list(alignment)].rename(columns=alignment),
    sales[list(alignment.values())].astype({"quantity": "float64"}),
)
source_labels = original["Объём двиг, л,"].map({"AT": AUTO, "MT": MANUAL})
recoverable = sales["brand"].eq("Renault") & invalid & source_labels.notna()
transmission.loc[recoverable] = source_labels.loc[recoverable]
cleaned["transmission"] = transmission.astype("object")
for column in CATEGORY_COLUMNS:
    cleaned[column] = cleaned[column].astype("category")

assert set(cleaned["transmission"].cat.categories) == {AUTO, MANUAL}
unchanged = sales.columns.difference(["region", "province", *CATEGORY_COLUMNS])
pd.testing.assert_frame_equal(sales[unchanged], cleaned[unchanged])
assert cleaned.shape == (21268, 17)
assert cleaned["quantity"].sum() == 35165

cleaned.to_csv(csv_target, **CSV_OPTIONS, index=False, date_format="%Y-%m-%d", lineterminator="\n")
cleaned.to_parquet(parquet_target, index=False, engine="pyarrow")
parquet_check = pd.read_parquet(parquet_target)
object_columns = cleaned.select_dtypes(include="object").columns
string_schema = dict.fromkeys(object_columns, "string")
pd.testing.assert_frame_equal(
    parquet_check.astype(string_schema), cleaned.astype(string_schema),
)
csv_check = pd.read_csv(
    csv_target, **CSV_OPTIONS, float_precision="round_trip", parse_dates=["sale_date"],
    dtype={**dict.fromkeys(CATEGORY_COLUMNS, "category"), "quantity": "Int64"},
)
pd.testing.assert_frame_equal(csv_check, cleaned)
for column in ["region", "province"]:
    mask = sales[column].ne(cleaned[column])
    print(column, mask.sum(), cleaned.loc[mask, column].unique().tolist())
print("Recovered:", recoverable.sum(), transmission.loc[recoverable].value_counts().to_dict())
print("Unresolved invalid labels:", sales.loc[invalid & ~recoverable, "transmission"].value_counts().to_dict())
print("Transmission:", cleaned["transmission"].value_counts(dropna=False).to_dict())
print("Categories:", {column: len(cleaned[column].cat.categories) for column in CATEGORY_COLUMNS})
print("Verified:", csv_target, parquet_target, cleaned.shape)
