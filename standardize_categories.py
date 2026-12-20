from pathlib import Path

import pandas as pd


CSV_OPTIONS = {"sep": ";", "decimal": ",", "encoding": "utf-8"}
COLUMNS = {
    "Год": "sale_year",
    "Месяц": "sale_month",
    "Компания": "company",
    "Бренд": "brand",
    "Модель": "model",
    "Год выпуска": "model_year",
    "Страна-производитель": "manufacturing_country",
    "Вид топлива": "fuel_type",
    "Объём двиг, л,": "engine_displacement_l",
    "Коробка передач": "transmission",
    "Тип привода": "drive_type",
    "Регион": "region",
    "Количество": "quantity",
    "Цена, USD": "unit_price_usd",
    "Продажа, USD": "sales_amount_usd",
    "Область": "province",
    "Сегментация 2013": "segment_2013",
    "Класс 2013": "class_2013",
}
COUNTRY_CODES = {
    "республика казахстан": "KAZ",
    "российская федерация": "RUS",
    "япония": "JPN",
    "турция": "TUR",
    "таиланд": "THA",
    "сша": "USA",
    "германия": "DEU",
    "uk": "GBR",
    "австрия": "AUT",
    "узбекистан": "UZB",
    "китай": "CHN",
    "корея": "KOR",
    "швеция": "SWE",
    "нидерланды": "NLD",
    "испания": "ESP",
    "бельгия": "BEL",
    "польша": "POL",
    "венгрия": "HUN",
    "белоруссия": "BLR",
}
FUEL_CODES = {
    "бензин": "F",
    "дизель": "D",
    "электро": "E",
    "электричество": "E",
    "гибрид": "HYB",
    "2": pd.NA,
    "1,6": pd.NA,
    "0": pd.NA,
}
DRIVE_CODES = {
    "4wd": "4WD",
    "awd": "4WD",
    "полный": "4WD",
    "полный привод": "4WD",
    "quattro": "4WD",
    "4motion": "4WD",
    "4x4": "4WD",
    "передний": "FWD",
    "передний(ff)": "FWD",
    "ff": "FWD",
    "fwd": "FWD",
    "задний": "RWD",
    "rwd": "RWD",
    "2wd": "2WD",
    "4x2": "2WD",
    # The Daewoo source label starts with the 4x2 wheel configuration.
    "4x2.2": "2WD",
    "0": pd.NA,
    "#н/д": pd.NA,
    "астана": pd.NA,
}

source = Path("outputs/autokz2019_initial_clean.csv")
target = Path("outputs/autokz2019_standardized.csv")
initial = pd.read_csv(source, **CSV_OPTIONS, float_precision="round_trip")
renamed = initial.rename(columns=COLUMNS, errors="raise")
cleaned = renamed.copy()

for column, mapping in [
    ("manufacturing_country", COUNTRY_CODES),
    ("fuel_type", FUEL_CODES),
    ("drive_type", DRIVE_CODES),
]:
    labels = renamed[column].astype("string").str.strip().str.casefold()
    if column == "drive_type":
        labels = labels.str.replace(r"\s+", "", regex=True).str.replace("х", "x", regex=False)

    unknown = labels[labels.notna() & ~labels.isin(mapping)].unique().tolist()
    if unknown:
        raise ValueError(f"{column}: unmapped labels {unknown}")

    cleaned[column] = labels.map(mapping).astype("string")
    assert cleaned.loc[labels.isna(), column].isna().all()
    print(column, cleaned[column].value_counts(dropna=False).to_dict())
    print("New missing values:", (labels.notna() & cleaned[column].isna()).sum())

unchanged_columns = renamed.columns.difference(["manufacturing_country", "fuel_type", "drive_type"])
pd.testing.assert_frame_equal(cleaned[unchanged_columns], renamed[unchanged_columns])
assert cleaned.shape == (21268, 18)
assert cleaned["quantity"].sum() == 35165
assert cleaned["manufacturing_country"].nunique() == 19

cleaned.to_csv(target, **CSV_OPTIONS, index=False, lineterminator="\n")
verified = pd.read_csv(
    target,
    **CSV_OPTIONS,
    float_precision="round_trip",
    dtype={"manufacturing_country": "string", "fuel_type": "string", "drive_type": "string"},
)
pd.testing.assert_frame_equal(verified, cleaned)
print("Verified:", target, verified.shape, "net sales:", verified["quantity"].sum())
