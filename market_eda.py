from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import pandas as pd


source = Path("outputs/autokz2019_typed.parquet")
target = Path("outputs/autokz2019_market_eda.png")
sales = pd.read_parquet(source)
model_year = pd.to_numeric(
    sales["model_year"].astype("string").str.replace(r"\s+", "", regex=True),
    errors="raise",
).astype("Int64")
monthly = sales.groupby("sale_date")["quantity"].sum(min_count=1).sort_index()

price_counts = pd.cut(
    sales["unit_price_usd"],
    bins=[0, 10000, 15000, 20000, 25000, 30000, 50000, 100000, float("inf")],
    labels=["≤10", "10–15", "15–20", "20–25", "25–30", "30–50", "50–100", ">100"],
).value_counts(sort=False)
volume_counts = pd.cut(
    sales["engine_displacement_l"],
    bins=[0, 1.5, 2, 2.5, 3, 4, 6, 9, float("inf")],
    labels=["≤1,5", "1,5–2", "2–2,5", "2,5–3", "3–4", "4–6", "6–9", ">9"],
).value_counts(sort=False)
year_counts = model_year.value_counts().reindex(range(2011, 2020), fill_value=0)
assert price_counts.sum() == sales["unit_price_usd"].count()
assert volume_counts.sum() == sales["engine_displacement_l"].count()
assert year_counts.sum() == model_year.count()
assert monthly.sum() == 35165
assert list(monthly.index.month) == list(range(1, 10))


def spaced_number(value, _position=None):
    return f"{value:,.0f}".replace(",", " ")


def pretty_axis(ax, title, caption, xlabel, ylabel="Записи"):
    ax.set_title(title, loc="left", fontsize=16, pad=26, fontweight="bold", color="#163047")
    ax.text(0, 1.03, caption, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9.5, color="#516577")
    ax.set_xlabel(xlabel, labelpad=8)
    ax.set_ylabel(ylabel, labelpad=8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#CEDAE1")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E5EDF2", linewidth=1)
    ax.tick_params(axis="both", length=0, pad=6)
    ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.yaxis.set_major_formatter(FuncFormatter(spaced_number))


def distribution(ax, counts, highlight):
    labels = [str(label) for label in counts.index]
    colors = ["#087C80" if label in highlight else "#9EC9CA" for label in labels]
    bars = ax.bar(labels, counts, width=0.68, color=colors)
    ax.set_ylim(0, counts.max() * 1.20)
    ax.bar_label(
        bars, labels=[spaced_number(n) if n else "" for n in counts],
        padding=4, fontsize=9, color="#304A5D",
    )


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": "#163047",
    "axes.labelcolor": "#516577",
    "xtick.color": "#516577",
    "ytick.color": "#516577",
})
fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.5), facecolor="white")
fig.subplots_adjust(left=.075, right=.97, top=.80, bottom=.125, hspace=.65, wspace=.28)
fig.text(.075, .948, "Продажи автомобилей в Казахстане", fontsize=25, fontweight="bold")
fig.text(.075, .906, "Январь–сентябрь 2019 года  •  Курсовой проект по анализу данных",
         fontsize=12, color="#516577")

ax = axes[0, 0]
pretty_axis(ax, "Цена за автомобиль", "21 268 записей с известной ценой", "Цена, тыс. USD")
distribution(ax, price_counts, {"10–15", "15–20"})

ax = axes[0, 1]
pretty_axis(ax, "Объём двигателя", "18 969 записей с известным объёмом", "Объём, л")
distribution(ax, volume_counts, {"1,5–2"})

ax = axes[1, 0]
pretty_axis(ax, "Год выпуска", "21 035 записей с известным годом", "Год выпуска")
distribution(ax, year_counts, {"2018", "2019"})

ax = axes[1, 1]
pretty_axis(ax, "Продажи по месяцам", "Количество машин с учётом возврата", "Месяц продажи", "Машины")
months = ["Янв", "Фев", "Мар", "Апр", "Май", "Июн", "Июл", "Авг", "Сен"]
ax.plot(months, monthly.to_numpy(dtype=float), marker="o", markersize=6, linewidth=2.6, color="#087C80")
ax.set_ylim(0, 5150)
for i, quantity in enumerate(monthly):
    ax.annotate(spaced_number(quantity), (i, int(quantity)), xytext=(0, 8),
                textcoords="offset points", ha="center", color="#304A5D", fontsize=9)

fig.text(.075, .048, "Распределения показывают число записей. Помесячный график суммирует количество машин.",
         color="#516577", fontsize=10)
fig.savefig(target, dpi=180, facecolor=fig.get_facecolor())
print("Saved:", target, target.stat().st_size)
print("Price 10–20k %:", round((price_counts.iloc[1:3].sum() / price_counts.sum()) * 100, 1))
print("Engine 1.5–2 L %:", round(volume_counts.iloc[1] / volume_counts.sum() * 100, 1))
print("2018–2019 model years %:", round(year_counts.loc[2018:].sum() / year_counts.sum() * 100, 1))
print("July to September change %:", round((monthly.iloc[-1] / monthly.iloc[6] - 1) * 100, 1))
