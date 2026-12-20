from pathlib import Path

import pandas as pd

source = Path("outputs/autokz2019.csv")
target = Path("outputs/autokz2019_initial_clean.csv")
options = {"sep": ";", "decimal": ",", "encoding": "utf-8"}
original = pd.read_csv(source, **options, float_precision="round_trip", low_memory=False)
nonempty = original.dropna(how="all")
unique = nonempty.drop_duplicates()
columns_to_remove = [
    "Наименование дилерского центра", "Форма расчета", "Сегмент",
    "Сегментация Eng", "Локализация производства", "Тип клиента", "Модификация",
]
prepared = unique.drop(columns=columns_to_remove)
assert original.shape == (39966, 25)
assert prepared.shape == (21268, 18)
assert prepared["Количество"].sum() == 35165
prepared.to_csv(target, **options, index=False)
print(f"Rows: {len(original)} -> {len(prepared)}")
