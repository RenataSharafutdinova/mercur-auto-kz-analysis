from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd


source = Path("outputs/autokz2019_typed.parquet")
table_path = Path("outputs/mercur_auto_market_comparison.csv")
figure_path = Path("outputs/mercur_auto_market_comparison.png")
all_sales = pd.read_parquet(source)
market = all_sales.loc[all_sales["region"].ne("Экспорт")].copy()
mercur = market.loc[market["company"].eq("Меркур Авто")].copy()
market_total = int(market["quantity"].sum())
mercur_total = int(mercur["quantity"].sum())
overall_share = 100 * mercur_total / market_total
assert (mercur_total, market_total) == (394, 34725)


def metrics(sales, column, prefix):
    net = sales.groupby(column, observed=True)["quantity"].sum().rename(f"{prefix}_net_units")
    positive = sales.loc[sales["quantity"].gt(0)]
    gross = positive.groupby(column, observed=True).agg(
        gross_units=("quantity", "sum"), gross_revenue_usd=("sales_amount_usd", "sum"),
    ).add_prefix(f"{prefix}_")
    return net.to_frame().join(gross)


def comparison(column, dimension):
    grouped = metrics(market, column, "market").join(metrics(mercur, column, "mercur"))
    count_columns = [c for c in grouped.columns if c.endswith("_units")]
    grouped[count_columns] = grouped[count_columns].fillna(0).astype("int64")
    revenue_columns = ["market_gross_revenue_usd", "mercur_gross_revenue_usd"]
    grouped[revenue_columns] = grouped[revenue_columns].fillna(0)
    grouped["mercur_market_share_pct"] = (
        100 * grouped["mercur_net_units"] / grouped["market_net_units"].replace(0, np.nan)
    )
    grouped["mercur_mix_pct"] = 100 * grouped["mercur_net_units"] / mercur_total
    grouped["market_mix_pct"] = 100 * grouped["market_net_units"] / market_total
    for prefix in ["market", "mercur"]:
        units = grouped[f"{prefix}_gross_units"].replace(0, np.nan)
        grouped[f"{prefix}_avg_usd_per_car"] = grouped[f"{prefix}_gross_revenue_usd"] / units
    grouped.index.name = "group"
    grouped = grouped.reset_index()
    grouped.insert(0, "dimension", dimension)
    assert grouped["market_net_units"].sum() == market_total
    assert grouped["mercur_net_units"].sum() == mercur_total
    assert grouped["mercur_market_share_pct"].dropna().between(0, 100).all()
    return grouped


market["total_label"] = "Все продажи внутри Казахстана"
mercur["total_label"] = "Все продажи внутри Казахстана"
total = comparison("total_label", "Всего")
brands = comparison("brand", "Марка")
regions = comparison("region", "Регион")
segments = comparison("segment_2013", "Сегмент 2013")
table = pd.concat([total, brands, regions, segments], ignore_index=True)
table.to_csv(table_path, index=False, sep=";", decimal=",", encoding="utf-8-sig", float_format="%.8f")
checked = pd.read_csv(table_path, sep=";", decimal=",")
pd.testing.assert_frame_equal(checked, table, check_exact=False, atol=1e-8, rtol=1e-8)

segment_labels = {
    "Легковые автомобили": "Легковые", "Внедорожники": "Внедорожники",
    "Коммерческие автомобили": "Коммерческие", "Минивэны": "Минивэны", "Пикапы": "Пикапы",
}
BLUE = "#126F7B"
GRAY = "#B4C4CE"
INK = "#163047"
MUTED = "#516577"


def integer(value, _position=None):
    return f"{value:,.0f}".replace(",", " ")


def percent(value, digits=1):
    return f"{value:.{digits}f}".replace(".", ",") + " %"


def pretty_axis(ax, title, caption, xlabel, xmax):
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=23)
    ax.text(0, 1.035, caption, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9, color=MUTED)
    ax.set_xlabel(xlabel, labelpad=6)
    ax.set_xlim(0, xmax)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E5EDF2", linewidth=1)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#CEDAE1")
    ax.tick_params(axis="both", length=0, pad=5, labelsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(4))


def share_bars(ax, data, title, caption, xmax, show_market=False, labels=None):
    active = data.loc[data["mercur_net_units"].gt(0)].sort_values("mercur_market_share_pct", ascending=False)
    names = active["group"].tolist()
    if labels:
        names = [labels[name] for name in names]
    bars = ax.barh(names, active["mercur_market_share_pct"], color=BLUE, height=.54)
    notes = []
    for group in active.itertuples(index=False):
        note = percent(group.mercur_market_share_pct, 0 if group.mercur_market_share_pct == 100 else 2)
        if show_market:
            note += f"  ({integer(group.mercur_net_units)} из {integer(group.market_net_units)})"
        notes.append(note)
    ax.bar_label(bars, labels=notes, padding=4, fontsize=9, color=INK)
    ax.invert_yaxis()
    pretty_axis(ax, title, caption, "Доля, %", xmax)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}".replace(".", ",")))
    if show_market:
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.spines["bottom"].set_bounds(0, 100)


def mix_bars(ax, label, title, names, market_mix, mercur_mix):
    y = np.arange(len(names))
    ax.barh(y - .17, mercur_mix, height=.30, color=BLUE)
    ax.barh(y + .17, market_mix, height=.30, color=GRAY)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    pretty_axis(ax, title, label, "Доля в продажах, %", 100)


plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
})
fig = plt.figure(figsize=(16.5, 9.6), facecolor="white")
grid = fig.add_gridspec(2, 3, left=.10, right=.965, bottom=.105, top=.79, hspace=.70, wspace=.52)
fig.text(.10, .949, "«Меркур Авто» на рынке Казахстана", fontsize=25, fontweight="bold")
fig.text(.10, .906, "Январь–сентябрь 2019 года  •  394 из 34 725 машин  •  Доля рынка 1,13 %",
         fontsize=12, color=MUTED)
fig.legend(handles=[
    plt.Rectangle((0, 0), 1, 1, color=BLUE, label="Меркур Авто"),
    plt.Rectangle((0, 0), 1, 1, color=GRAY, label="Весь рынок"),
], loc="upper right", bbox_to_anchor=(.965, .885), ncol=2, frameon=False, labelcolor=MUTED)

share_bars(fig.add_subplot(grid[0, 0]), brands, "Доля по маркам", "Марки с продажами автоцентра", 150, True)
share_bars(fig.add_subplot(grid[0, 1]), regions, "Доля по регионам", "Шесть городов с продажами автоцентра", 4.1)
share_bars(fig.add_subplot(grid[0, 2]), segments, "Доля по сегментам", "Классификация 2013 года", 2.0, labels=segment_labels)

ax = fig.add_subplot(grid[1, 0])
overall = total.iloc[0]
by_brand = brands.set_index("group")
vw = by_brand.loc["Volkswagen"]
y = np.arange(2)
bars_mercur = ax.barh(y - .18, [overall.mercur_avg_usd_per_car, vw.mercur_avg_usd_per_car], .32, color=BLUE)
bars_market = ax.barh(y + .18, [overall.market_avg_usd_per_car, vw.market_avg_usd_per_car], .32, color=GRAY)
for bars in [bars_mercur, bars_market]:
    ax.bar_label(bars, labels=[integer(bar.get_width()) for bar in bars], padding=4, color=INK, fontsize=8.5)
ax.set_yticks(y, ["Все марки", "Volkswagen"])
ax.invert_yaxis()
pretty_axis(ax, "Средний чек на машину", "Выручка ÷ количество проданных машин", "USD на машину", 50000)
ax.xaxis.set_major_formatter(FuncFormatter(integer))

names = ["Volkswagen", "Porsche", "Audi"]
market_mix = by_brand.loc[names, "market_mix_pct"].tolist()
mercur_mix = by_brand.loc[names, "mercur_mix_pct"].tolist()
mix_bars(fig.add_subplot(grid[1, 1]), "Три марки автоцентра и остальной рынок", "Структура по маркам",
         names + ["Другие"], market_mix + [100 - sum(market_mix)], mercur_mix + [0])

segment_table = segments.sort_values("market_net_units", ascending=False)
mix_bars(fig.add_subplot(grid[1, 2]), "Продажи в штуках по сегментам", "Структура по сегментам",
         [segment_labels[label] for label in segment_table["group"]],
         segment_table["market_mix_pct"], segment_table["mercur_mix_pct"])

fig.text(.10, .035, "Рынок включает «Меркур Авто» и исключает экспорт. Доли учитывают возврат, средний чек рассчитан по положительным продажам.",
         color=MUTED, fontsize=9.5)
fig.savefig(figure_path, dpi=180, facecolor=fig.get_facecolor())

brand_revenue_share = by_brand.loc[["Audi", "Porsche"], "mercur_gross_revenue_usd"].sum() / overall.mercur_gross_revenue_usd
print("Overall:", total.to_string(index=False))
print("Check premium %", (overall.mercur_avg_usd_per_car / overall.market_avg_usd_per_car - 1) * 100)
print("VW premium %", (vw.mercur_avg_usd_per_car / vw.market_avg_usd_per_car - 1) * 100)
print("Audi and Porsche revenue %:", brand_revenue_share * 100)
print("Saved:", table_path.stat().st_size, figure_path.stat().st_size, "table rows:", len(table))
