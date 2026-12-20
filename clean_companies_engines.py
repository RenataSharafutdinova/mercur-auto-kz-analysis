from pathlib import Path

import pandas as pd


CSV_OPTIONS = {"sep": ";", "decimal": ",", "encoding": "utf-8", "float_precision": "round_trip"}
COMPANY_ALIASES = {
    "mercur autos": "Меркур Авто",
    "mercur auto": "Меркур Авто",
    "меркур авто": "Меркур Авто",
    "ravon motors kazakstan": "Равон Моторс Казахстан",
    "autokapital": "Автокапитал",
    "mmc rus": "ММС Рус",
    "caspian motors": "Каспиан Моторс",
    "hino motors": "Хино Моторс Казахстан",
}
categorical_source = Path("outputs/autokz2019_numeric_dates.csv")
original_source = Path("outputs/autokz2019.csv")
target = Path("outputs/autokz2019_companies_engines.csv")
sales = pd.read_csv(categorical_source, **CSV_OPTIONS, dtype={"quantity": "Int64"}, parse_dates=["sale_date"])
cleaned = sales.copy()

company = sales["company"].str.replace(r"\s+", " ", regex=True).str.strip()
canonical = {}
for label in company.value_counts().index:
    canonical.setdefault(label.casefold(), label)
canonical.update(COMPANY_ALIASES)
cleaned["company"] = company.str.casefold().map(canonical)

engine = (
    sales["engine_displacement_l"].astype("string").str.strip().str.upper()
    .str.rstrip(",").str.replace(",", ".", regex=False)
)
brand = sales["brand"].str.strip().str.casefold()
model = sales["model"].str.strip().str.casefold()

volume = engine.str.extract(
    r"^(\d+(?:\.\d+)?)\s*(?:L|MPI|GDI|T-GDI|G|T|H|TURBO|CRDI(?:\s+[WV]GT)?)?$",
    expand=False,
)
volume = pd.to_numeric(volume, errors="raise").astype("Float64")
unsupported = engine.notna() & volume.isna()
assert set(engine.loc[unsupported].unique()) == {"MT", "AT", "#Н/Д", "88 KWH", "400 Л.С."}

# Wrongly placed Renault displacement can be recovered from the original fuel column.
original = pd.read_csv(original_source, **CSV_OPTIONS, low_memory=False).drop_duplicates().reset_index(drop=True)
alignment = {
    "Бренд": "brand", "Модель": "model", "Объём двиг, л,": "engine_displacement_l",
    "Компания": "company", "Количество": "quantity", "Цена, USD": "unit_price_usd",
    "Продажа, USD": "sales_amount_usd",
}
pd.testing.assert_frame_equal(
    original[list(alignment)].rename(columns=alignment),
    sales[list(alignment.values())].astype({"quantity": "float64"}),
)
source_fuel = original["Вид топлива"].astype("string").str.strip()
renault_shift = (
    brand.eq("renault") & model.isin(["duster", "sandero"])
    & engine.isin(["MT", "AT", "0"]) & source_fuel.isin(["1,6", "2"])
)
volume = volume.mask(volume.eq(0))
volume.loc[renault_shift] = source_fuel.loc[renault_shift].map({"1,6": 1.6, "2": 2.0})

niva = brand.eq("chevrolet") & model.eq("niva")
niva_anomaly = niva & volume.gt(1.7)
assert set(volume.loc[niva_anomaly]) == {liters + 0.7 for liters in range(2, 27)}
volume.loc[niva_anomaly] = 1.7

jaguar_ipace = brand.eq("jaguar") & model.eq("i-pace")
assert engine.loc[jaguar_ipace].dropna().eq("400 Л.С.").all()
assert volume.loc[jaguar_ipace].isna().all()
cleaned["engine_displacement_l"] = volume

remaining = sales.columns.difference(["company", "engine_displacement_l"])
pd.testing.assert_frame_equal(sales[remaining], cleaned[remaining])
assert cleaned["company"].notna().all()
assert cleaned.loc[niva, "engine_displacement_l"].eq(1.7).all()
assert len(cleaned) == 21268
assert cleaned["quantity"].sum() == 35165

output_options = {key: value for key, value in CSV_OPTIONS.items() if key != "float_precision"}
cleaned.to_csv(target, **output_options, index=False, date_format="%Y-%m-%d", lineterminator="\n")
verified = pd.read_csv(
    target, **CSV_OPTIONS, dtype={"quantity": "Int64"},
    parse_dates=["sale_date"],
)
verified["engine_displacement_l"] = verified["engine_displacement_l"].astype("Float64")
pd.testing.assert_frame_equal(verified, cleaned)

mercur = cleaned.company.eq("Меркур Авто")
print("Companies:", sales.company.nunique(), "->", cleaned.company.nunique(), "names changed:", sales.company.ne(cleaned.company).sum())
print("Mercur rows and cars:", mercur.sum(), cleaned.loc[mercur, "quantity"].sum())
print("Niva corrected:", niva_anomaly.sum(), "total:", niva.sum())
print("Jaguar incorrect power values:", engine.loc[jaguar_ipace].notna().sum())
print("Renault recovered:", renault_shift.sum(), volume.loc[renault_shift].value_counts().to_dict())
print("Engine missing:", sales.engine_displacement_l.isna().sum(), "->", volume.isna().sum())
print("Engine range:", volume.min(), volume.max())
print("Verified:", target, verified.shape)
