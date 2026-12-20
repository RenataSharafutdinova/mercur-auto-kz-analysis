from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import pandas as pd


source = Path("outputs/autokz2019_typed.parquet")
figure_path = Path("outputs/autokz2019_market_segments.png")
table_path = Path("outputs/autokz2019_market_segments.csv")
sales = pd.read_parquet(source)
domestic = sales.loc[sales["region"].ne("Экспорт")].copy()
export_quantity = sales.loc[sales["region"].eq("Экспорт"), "quantity"].sum()
domestic_total = domestic["quantity"].sum()
assert domestic_total + export_quantity == sales["quantity"].sum() == 35165

domestic["model_label"] = domestic["brand"] + " " + domestic["model"]
domestic["fuel_label"] = domestic["fuel_type"].astype("string").map({
    "F": "Бензин", "D": "Дизель", "E": "Электро", "HYB": "Гибрид",
})
titles = {
    "brand": "Марки", "model_label": "Модели", "region": "Регионы",
    "fuel_label": "Виды топлива", "transmission": "Коробки передач",
}
tables = {}
for column, title in titles.items():
    by_group = (
        domestic.assign(group=domestic[column].astype("string").fillna("Не указано"))
        .groupby("group", as_index=False)["quantity"].sum(min_count=1)
        .sort_values(["quantity", "group"], ascending=[False, True], ignore_index=True)
    )
    assert by_group["quantity"].notna().all()
    assert by_group["quantity"].sum() == domestic_total
    by_group["share_percent"] = (100 * by_group["quantity"] / domestic_total).round(2)
    by_group.insert(0, "dimension", title)
    tables[column] = by_group
full_table = pd.concat(tables.values(), ignore_index=True)
full_table.to_csv(table_path, index=False, sep=";", decimal=",", encoding="utf-8-sig")
pd.testing.assert_frame_equal(
    pd.read_csv(table_path, sep=";", decimal=",").astype(full_table.dtypes.to_dict()),
    full_table,
)

def number(value, _position=None):
    return f"{value:,.0f}".replace(",", " ")


def draw_bars(ax, column, limit=None):
    table = tables[column]
    visible = table if limit is None else table.head(limit)
    caption = f"Первые {limit} из {len(table)}" if limit else "Доли от всех продаж внутри страны"
    ax.set_title(titles[column], loc="left", fontsize=15, fontweight="bold", pad=23)
    ax.text(0, 1.028, caption, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9, color="#516577")
    labels = visible["group"].tolist()
    values = visible["quantity"].astype(int).tolist()
    colors = ["#9AA7B1" if label == "Не указано" else
              "#087C80" if i == 0 else "#9EC9CA" for i, label in enumerate(labels)]
    bars = ax.barh(labels, values, height=.59, color=colors)
    ax.invert_yaxis()
    counts = [number(value) for value in values]
    if limit is None:
        counts = [
            f"{count}  ·  {share:.2f} %".replace(".", ",")
            for count, share in zip(counts, visible["share_percent"], strict=True)
        ]
    ax.bar_label(bars, labels=counts, padding=4, fontsize=9, color="#304A5D")
    ax.set_xlim(0, max(values) * (1.33 if limit is None else 1.22))
    ax.set_xlabel("Машины", labelpad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E5EDF2", linewidth=1)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#CEDAE1")
    ax.tick_params(axis="both", length=0, pad=5, labelsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
    ax.xaxis.set_major_formatter(FuncFormatter(number))


plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": "#163047",
    "axes.labelcolor": "#516577", "xtick.color": "#516577", "ytick.color": "#516577",
})
fig = plt.figure(figsize=(16.5, 9.5), facecolor="white")
grid = fig.add_gridspec(2, 6, left=.115, right=.965, bottom=.105, top=.80, hspace=.65, wspace=1.30)
for column, slots in [
    ("brand", grid[0, 0:2]),
    ("model_label", grid[0, 2:4]),
    ("region", grid[0, 4:6]),
    ("fuel_label", grid[1, 0:3]),
    ("transmission", grid[1, 3:6]),
]:
    draw_bars(fig.add_subplot(slots), column, limit=8 if column in {"brand", "model_label", "region"} else None)

fig.text(.115, .944, "Структура продаж автомобилей в Казахстане", fontsize=24, fontweight="bold")
fig.text(.115, .901, "Январь–сентябрь 2019 года  •  34 725 машин на внутреннем рынке", fontsize=12, color="#516577")
fig.text(.115, .038, "Количество машин учитывает возврат. 440 машин с пометкой «Экспорт» исключены.",
         fontsize=10, color="#516577")
fig.savefig(figure_path, dpi=170, facecolor=fig.get_facecolor())

brands = tables["brand"].set_index("group")["quantity"]
regions = tables["region"].set_index("group")["quantity"]
fuel = tables["fuel_label"].set_index("group")["quantity"]
gear = tables["transmission"].set_index("group")["quantity"]
diesel = domestic.loc[domestic["fuel_type"].eq("D")]
print("Saved", figure_path.stat().st_size, table_path.stat().st_size, len(full_table))
print("Lada %", brands["Lada"] / domestic_total * 100)
print("Top 3 brands %", brands.head(3).sum() / domestic_total * 100)
print("Two largest cities %", regions.head(2).sum() / domestic_total * 100)
print("Petrol known %", fuel["Бензин"] / (domestic_total - fuel["Не указано"]) * 100)
print("Automatic known %", gear["Автомат"] / (domestic_total - gear["Не указано"]) * 100)
print("Diesel commercial %", diesel.loc[diesel["segment_2013"].eq("Коммерческие автомобили"), "quantity"].sum() / diesel["quantity"].sum() * 100)
