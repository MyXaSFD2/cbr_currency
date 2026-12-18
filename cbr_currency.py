"""
Курсы валют ЦБ РФ: динамика, вариация, распределение, корреляция и регрессия.
Куриленко С.А., ПИ-403Б, кафедра АСУ, УУНиТ
Дисциплина «Большие данные», преподаватель Арьков В.Ю.

Скрипт берёт с сайта Банка России официальные курсы доллара, евро, юаня и тенге
за 2025 год и применяет к ним методы из лекций 4–12 и практик 1–7:
«исправленный» график курса (разбор графика ЦБ из лекции №8), средние величины
(в том числе хронологическую взвешенную для моментного ряда), показатели
динамики, показатели вариации, распределение и правило трёх сигм, корреляцию
Пирсона/Спирмена/Кендалла, регрессию (LinearRegression), OLAP-свёртку
и структуру (бивалютная корзина).

Установка библиотек (один раз):
    pip install requests pandas numpy matplotlib scipy scikit-learn openpyxl
Запуск:
    python cbr_currency.py
Результат: папка results/ с графиками (PNG) и Excel-файлом.
"""



# ======================================================================
# Курсы валют ЦБ РФ
# ======================================================================


# ======================================================================
# 0. Параметры
# ======================================================================

import os
import time
import requests
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import norm, gaussian_kde
from sklearn.linear_model import LinearRegression

DATE_FROM = "2025-01-01"   # начало периода
DATE_TILL = "2025-12-31"   # конец периода

# Коды валют в справочнике ЦБ
CODES = {"USD": "R01235",   # доллар США
         "EUR": "R01239",   # евро
         "CNY": "R01375",   # китайский юань
         "KZT": "R01335"}   # казахстанский тенге (номинал 100)
MAIN = "USD"               # главная валюта для подробного разбора

CBR = "https://www.cbr.ru/scripts/XML_dynamic.asp"

OUT = "results"
os.makedirs(OUT, exist_ok=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

def savefig(name):
    # Сохраняет текущий график в results/ и показывает окно
    path = os.path.join(OUT, name + ".png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print("График сохранён:", path)
    plt.show()


# ======================================================================
# 1. Загрузка данных с сайта ЦБ РФ (Extract)
# ======================================================================

def cbr_rates(code):
    # Возвращает Series: дата -> курс в рублях за 1 единицу валюты
    d1 = pd.Timestamp(DATE_FROM).strftime("%d/%m/%Y")
    d2 = pd.Timestamp(DATE_TILL).strftime("%d/%m/%Y")
    r = requests.get(CBR, params={"date_req1": d1, "date_req2": d2, "VAL_NM_RQ": code},
                     headers={"User-Agent": "Mozilla/5.0 (student script)"}, timeout=30)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    dates, values = [], []
    for rec in root.findall("Record"):
        nominal = float(rec.find("Nominal").text.replace(",", "."))
        value = float(rec.find("Value").text.replace(",", "."))
        dates.append(pd.to_datetime(rec.get("Date"), format="%d.%m.%Y"))
        values.append(value / nominal)          # курс за 1 единицу (у тенге номинал 100)
    return pd.Series(values, index=dates, name=code)

raw = {}
for name, code in CODES.items():
    raw[name] = cbr_rates(code)
    print(f"{name}: загружено {len(raw[name])} курсов")
    time.sleep(0.3)

# Transform: таблица «дата × валюта». ЦБ устанавливает курс не каждый день
# (нет записей на выходные и праздники), поэтому это моментный ряд с неравными промежутками.
rates = pd.DataFrame(raw).sort_index().dropna()
d0, d1 = rates.index[0], rates.index[-1]
print(f"Дат с курсами: {len(rates)}, с {d0:%d.%m.%Y} по {d1:%d.%m.%Y}")
print(rates.head().round(4).to_string())


# ----------------------------------------------------------------------
# 1.1. Метаданные набора (как в ПР №1)
# ----------------------------------------------------------------------

meta = pd.DataFrame({
    "Код ЦБ": list(CODES.values()),
    "Тип ряда": "моментный",
    "Единицы": "руб. за 1 ед.",
    "Наблюдений": rates.count().values,
    "Мин": rates.min().values,
    "Макс": rates.max().values,
}, index=pd.Index(list(CODES), name="Валюта"))
print(f"\nМетаданные: официальные курсы Банка России, {d0:%d.%m.%Y}–{d1:%d.%m.%Y}")
print(meta.round(4).to_string())


# ======================================================================
# 2. «Исправленный» график курса (разбор графика ЦБ из лекции №8)
# ======================================================================
# Учитываем недостатки, найденные в лекции №8: подписаны оси и единицы,
# указан источник, изменение за период подписано в процентах, отмечены
# минимум, максимум и среднее, добавлено скользящее среднее, одна точность чисел.

y = rates[MAIN]
ch = y.iloc[-1] / y.iloc[0] * 100 - 100
fig, ax = plt.subplots(figsize=(13, 5.5))
ax.plot(y.index, y, color="#0f8b8d", lw=1.6, marker="o", ms=2.5, label="Курс ЦБ на дату")
ax.plot(y.index, y.rolling(20).mean(), color="#ec9a29", lw=2, label="Скользящее среднее, 20 дат")
ax.axhline(y.mean(), color="gray", ls="--", lw=1, label=f"Среднее за период {y.mean():.2f}")
for t, lab, dy in [(y.idxmax(), "макс", 14), (y.idxmin(), "мин", -22)]:
    ax.scatter([t], [y[t]], color="#c0392b", zorder=4, s=40)
    ha = "left" if t < y.index[len(y) // 2] else "right"
    ax.annotate(f"{lab} {y[t]:.2f} ({t:%d.%m})", (t, y[t]), ha=ha, fontsize=9, color="#c0392b",
                xytext=(6 if ha == "left" else -6, dy), textcoords="offset points")
ax.margins(y=0.12)
ax.set_title(f"Рис. 1. Курс {MAIN} к рублю, {d0:%d.%m.%Y}–{d1:%d.%m.%Y}. Источник: Банк России\n"
             f"{y.iloc[0]:.2f} → {y.iloc[-1]:.2f} руб. за 1 {MAIN} ({ch:+.1f}% за период)")
ax.set_xlabel("Дата"); ax.set_ylabel(f"руб. за 1 {MAIN}")
ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.2f"))
ax.grid(alpha=0.3); ax.legend(loc="best")
savefig("рис_1_курс_исправленный")

# Сравнение валют в одном масштабе: % от начального значения (лекция №8, п. 7)
base = rates / rates.iloc[0] * 100
fig, ax = plt.subplots(figsize=(13, 5))
for c in base.columns:
    ax.plot(base.index, base[c], lw=1.6, label=f"{c} ({base[c].iloc[-1] - 100:+.1f}%)")
ax.axhline(100, color="black", lw=1)
ax.set_title("Рис. 2. Курсы валют в % от значения на начало периода (база = 100)")
ax.set_ylabel("%"); ax.grid(alpha=0.3); ax.legend()
savefig("рис_2_сравнение_валют")


# ======================================================================
# 3. Средний курс: какая средняя правильная (лекция №5, ПР №6)
# ======================================================================
# Курс — моментный ряд: значение на дату. Промежутки между датами разные
# (на выходные и праздники ЦБ курс не устанавливает), поэтому верная средняя —
# хронологическая взвешенная, где веса — длительность промежутков в днях.

def chrono_simple(v):
    return (v[0] / 2 + v[1:-1].sum() + v[-1] / 2) / (len(v) - 1)

def chrono_weighted(s):
    dt = np.diff(s.index.values).astype("timedelta64[D]").astype(float)   # дни между датами
    v = s.values
    return (((v[:-1] + v[1:]) / 2) * dt).sum() / dt.sum()

rows = {}
for c in rates.columns:
    v = rates[c].values
    rows[c] = {
        "Арифметическая простая": v.mean(),
        "Хронологическая простая": chrono_simple(v),
        "Хронологическая взвешенная (верная)": chrono_weighted(rates[c]),
        "Гармоническая": len(v) / (1 / v).sum(),
        "Геометрическая": np.exp(np.log(v).mean()),
        "Квадратическая": np.sqrt((v ** 2).mean()),
        "Медиана": np.median(v),
    }
means = pd.DataFrame(rows)
print("\nСредний курс за период, руб.:")
print(means.round(4).to_string())
ok = all(means.loc["Гармоническая", c] <= means.loc["Геометрическая", c]
         <= means.loc["Арифметическая простая", c] <= means.loc["Квадратическая", c] for c in rates)
print("Правило мажорантности (гарм ≤ геом ≤ арифм ≤ квадр) выполняется:", ok)
dt = np.diff(rates.index.values).astype("timedelta64[D]").astype(float)
print("Длительность промежутков между датами, дней:",
      pd.Series(dt).value_counts().sort_index().to_dict())


# ======================================================================
# 4. Показатели динамики по месяцам (ПР №7, лекция №12)
# ======================================================================

yv_s = rates[MAIN].resample("ME").last()
yv = yv_s.values
dyn = pd.DataFrame(index=pd.Index(yv_s.index.strftime("%m.%Y"), name="Месяц"))
dyn["y, руб."] = yv
dyn["Δ цеп, руб."] = np.r_[np.nan, np.diff(yv)]
dyn["Δ баз, руб."] = yv - yv[0]
dyn["Tр цеп, %"] = np.r_[np.nan, yv[1:] / yv[:-1] * 100]
dyn["Tр баз, %"] = yv / yv[0] * 100
dyn["Tпр цеп, %"] = dyn["Tр цеп, %"] - 100
dyn["Tпр баз, %"] = dyn["Tр баз, %"] - 100
dyn["A (1%), руб."] = np.r_[np.nan, yv[:-1] / 100]
print(f"\nПоказатели динамики {MAIN} (курс на конец месяца):")
print(dyn.round(3).to_string())

n = len(yv)
k_mean = (yv[-1] / yv[0]) ** (1 / (n - 1))
print(f"Средний абсолютный прирост: {(yv[-1] - yv[0]) / (n - 1):+.3f} руб. в месяц")
print(f"Средний темп роста (геометрическая): {k_mean * 100:.2f} %, "
      f"средний темп прироста: {(k_mean - 1) * 100:+.2f} % в месяц")
print(f"Для сравнения, арифметическое цепных темпов прироста: {dyn['Tпр цеп, %'].mean():+.2f} %")
print(f"Проверка: Σ Δцеп = {np.nansum(dyn['Δ цеп, руб.']):.3f} = Δбаз {dyn['Δ баз, руб.'].iloc[-1]:.3f}; "
      f"Π Kр цеп = {np.nanprod(dyn['Tр цеп, %'] / 100):.4f} = Kр баз {yv[-1] / yv[0]:.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8))
ax1.plot(dyn.index, dyn["y, руб."], marker="o", color="#6a1b9a", lw=2)
for i, v in enumerate(dyn["y, руб."]):
    ax1.annotate(f"{v:.2f}", (i, v), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
ax1.set_title(f"Рис. 3. {MAIN}: курс на конец месяца, руб.")
ax1.tick_params(axis="x", rotation=45); ax1.grid(alpha=0.3)
chain = dyn["Tпр цеп, %"].dropna()
bars = ax2.bar(chain.index, chain.values,
               color=["#c0392b" if v < 0 else "#00838f" for v in chain])
ax2.bar_label(bars, fmt="%.1f%%", fontsize=8)
ax2.axhline((k_mean - 1) * 100, ls="--", color="gray", label=f"Средний Tпр = {(k_mean - 1) * 100:.2f}%")
ax2.set_title("Рис. 4. Цепные темпы прироста, %")
ax2.tick_params(axis="x", rotation=45); ax2.grid(axis="y", alpha=0.3); ax2.legend()
plt.tight_layout(); savefig("рис_3-4_динамика")


# ======================================================================
# 5. OLAP: свёртка по месяцам и кварталам (лекции №4, №5)
# ======================================================================

long = rates.stack().rename("Курс").reset_index()
long.columns = ["Дата", "Валюта", "Курс"]
long["Квартал"] = "Q" + long["Дата"].dt.quarter.astype(str)
long["Месяц"] = long["Дата"].dt.month

print("\nСредний курс по кварталам (roll-up), руб.:")
q_pivot = long.pivot_table(index="Валюта", columns="Квартал", values="Курс", aggfunc="mean")
print(q_pivot.round(3).to_string())
print(f"\nDrill-down: {MAIN} по месяцам (мин / среднее / макс), руб.:")
print(long[long["Валюта"] == MAIN].groupby("Месяц")["Курс"].agg(["min", "mean", "max"]).round(3).to_string())


# ======================================================================
# 6. Структура: бивалютная корзина 0,55 USD + 0,45 EUR (лекция №12)
# ======================================================================
# Бивалютная корзина — старый ориентир ЦБ. Смотрим, из каких частей
# состоит её стоимость и какая валюта сколько дала изменения (в п.п.).

w = {"USD": 0.55, "EUR": 0.45}
basket = sum(w[c] * rates[c] for c in w)
part0 = pd.Series({c: w[c] * rates[c].iloc[0] for c in w})
part1 = pd.Series({c: w[c] * rates[c].iloc[-1] for c in w})
struct = pd.DataFrame({
    "Доля на начало, %": part0 / part0.sum() * 100,
    "Доля на конец, %": part1 / part1.sum() * 100,
})
struct["Изменение доли, п.п."] = struct["Доля на конец, %"] - struct["Доля на начало, %"]
struct["Вклад в изменение корзины, п.п."] = (part1 - part0) / part0.sum() * 100
print(f"\nБивалютная корзина: {basket.iloc[0]:.2f} → {basket.iloc[-1]:.2f} руб. "
      f"({basket.iloc[-1] / basket.iloc[0] * 100 - 100:+.2f} %)")
print(struct.round(2).to_string())
print(f"Сумма вкладов = {struct['Вклад в изменение корзины, п.п.'].sum():.2f} п.п. = изменение корзины")


# ======================================================================
# 7. Показатели вариации ежедневных изменений курса (ПР №3)
# ======================================================================

ret = rates.pct_change().dropna() * 100          # изменение курса от даты к дате, %

def variation(x):
    m = x.mean()
    D = ((x - m) ** 2).mean()
    q1, q3 = x.quantile([0.25, 0.75])
    return pd.Series({
        "n": len(x), "Среднее, %": m, "Медиана, %": x.median(),
        "Мин, %": x.min(), "Макс, %": x.max(), "Размах R, п.п.": x.max() - x.min(),
        "Ср. линейное откл. d̄": (x - m).abs().mean(),
        "Дисперсия D (смещ.)": D, "σ (смещ., ddof=0)": np.sqrt(D), "s (несмещ., ddof=1)": x.std(),
        "Q1, %": q1, "Q3, %": q3, "IQR": q3 - q1,
    })

var_tab = ret.apply(variation).T
var_tab["V уровня курса = σ/x̄·100, %"] = rates.std(ddof=0) / rates.mean() * 100
print("\nПоказатели вариации ежедневных изменений курса:")
print(var_tab.round(3).to_string())

fig, ax = plt.subplots(figsize=(10, 5))
ax.boxplot([ret[c] for c in ret.columns], showmeans=True,
           meanprops=dict(marker="^", markerfacecolor="#c0392b", markeredgecolor="#c0392b"),
           medianprops=dict(color="#1f3a93", lw=2),
           flierprops=dict(marker="o", markerfacecolor="#f39c12", markersize=5))
ax.set_xticks(range(1, len(ret.columns) + 1), ret.columns)
ax.axhline(0, color="black", lw=0.8)
ax.set_title("Рис. 5. Ящики с усами ежедневных изменений курса, % (выбросы по правилу 1,5·IQR)")
ax.set_ylabel("%"); ax.grid(axis="y", alpha=0.3)
savefig("рис_5_ящики_с_усами")


# ======================================================================
# 8. Распределение ежедневных изменений курса (лекции №6, №7, №8)
# ======================================================================

r = ret[MAIN]
m, s = r.mean(), r.std()
k_bins = round(1 + np.log2(len(r)))               # формула Стёрджеса
xs = np.linspace(r.min(), r.max(), 400)
kde = gaussian_kde(r)
mode = xs[np.argmax(kde(xs))]                      # мода — вершина KDE

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
ax1.hist(r, bins=k_bins, density=True, color="#5f3dc4", alpha=0.4, edgecolor="white",
         label=f"Гистограмма (Стёрджес: {k_bins} корзин)")
ax1.plot(xs, kde(xs), color="#f08c00", lw=2.5, label="KDE (сглаженная)")
ax1.plot(xs, norm.pdf(xs, m, s), "k--", lw=2, label=f"N({m:.3f}; {s:.3f})")
for k in (-3, 3):
    ax1.axvline(m + k * s, color="red", ls=":")
ax1.axvline(m, color="#f08c00", lw=1.5, label=f"Среднее {m:.3f}")
ax1.axvline(r.median(), color="#2b8a3e", lw=1.5, ls="--", label=f"Медиана {r.median():.3f}")
ax1.axvline(mode, color="#c2255c", lw=1.5, ls=":", label=f"Мода (KDE) {mode:.3f}")
ax1.set_title(f"Рис. 6. Плотность распределения изменений курса {MAIN}, %")
ax1.legend(fontsize=8); ax1.grid(alpha=0.3)

xsort = np.sort(r.values)
ax2.step(xsort, np.arange(1, len(r) + 1) / len(r), where="post", color="#5f3dc4", lw=2,
         label="Эмпирическая F(x)")
ax2.plot(xs, norm.cdf(xs, m, s), "k--", lw=2, label="Теоретическая CDF")
q95 = r.quantile(0.95)
ax2.axhline(0.95, color="gray", ls=":")
ax2.axvline(q95, color="#c0392b", ls=":", label=f"Квантиль 95% = {q95:.2f}%")
ax2.set_title("Рис. 7. Функция распределения и процентная точка 95%")
ax2.legend(fontsize=9); ax2.grid(alpha=0.3)
plt.tight_layout(); savefig("рис_6-7_распределение")

sig = pd.DataFrame({
    "Факт, %": [((r - m).abs() <= k * s).mean() * 100 for k in (1, 2, 3)],
    "Нормальный закон, %": [(norm.cdf(k) - norm.cdf(-k)) * 100 for k in (1, 2, 3)],
}, index=["±1σ", "±2σ", "±3σ"])
print(f"\nПравило трёх сигм для изменений курса {MAIN}:")
print(sig.round(2).to_string())
out = r[(r - m).abs() > 3 * s]
print(f"Асимметрия {r.skew():.2f}, эксцесс {r.kurt():.2f}; "
      f"Шапиро–Уилк p = {stats.shapiro(r).pvalue:.4f}")
print(f"Квантиль 95%: эмпирический {q95:.3f} %, по нормальному закону "
      f"{norm.ppf(0.95, m, s):.3f} % (norm.ppf)")
print("Даты за пределами 3σ:")
print(out.round(3).to_frame("Изменение, %").to_string())


# ======================================================================
# 9. Корреляция изменений курсов: r, ρ, τ (лекция №9, ПР №4)
# ======================================================================

corr = {mth: ret.corr(method=mth) for mth in ["pearson", "spearman", "kendall"]}
names = {"pearson": "Пирсон r", "spearman": "Спирмен ρ", "kendall": "Кендалл τ"}

fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
for ax, (mth, c) in zip(axes, corr.items()):
    ax.imshow(c.values, cmap="PiYG", vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), c.columns)
    ax.set_yticks(range(len(c)), c.index)
    for i in range(len(c)):
        for j in range(len(c)):
            ax.text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center", fontsize=10)
    ax.set_title(names[mth])
fig.suptitle("Рис. 8. Матрицы корреляций ежедневных изменений курсов", fontsize=14)
plt.tight_layout(); savefig("рис_8_корреляции")

pairs = [(a, b) for i, a in enumerate(rates.columns) for b in rates.columns[i + 1:]]
cmp = pd.DataFrame({names[mth]: [corr[mth].loc[a, b] for a, b in pairs] for mth in corr},
                   index=[f"{a} – {b}" for a, b in pairs])
print("\nКорреляция изменений курсов по парам:")
print(cmp.round(3).to_string())


# ======================================================================
# 10. Регрессия: как юань зависит от доллара (лекции №9, №10, ПР №5)
# ======================================================================

X_NAME, Y_NAME = "USD", "CNY"
x = ret[X_NAME].values.reshape(-1, 1)
yy = ret[Y_NAME].values
reg = LinearRegression().fit(x, yy)
a, b = reg.intercept_, reg.coef_[0]
R2 = reg.score(x, yy)
rr = np.corrcoef(ret[X_NAME], ret[Y_NAME])[0, 1]
d = LinearRegression().fit(yy.reshape(-1, 1), ret[X_NAME].values).coef_[0]   # x по y
resid = yy - reg.predict(x)

print(f"\nУравнение регрессии: {Y_NAME} = {a:.4f} + {b:.4f}·{X_NAME}")
print(f"R² = {R2:.4f}, r = {rr:.4f}, r² = {rr ** 2:.4f}")
print(f"Проверка: b·d = {b * d:.4f} = r²; b = r·sy/sx = "
      f"{rr * yy.std() / ret[X_NAME].std(ddof=0):.4f}")
print(f"Смысл: если доллар за день подорожал на 1 %, юань в среднем дорожает на {b:.2f} %.")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
xx = np.linspace(x.min(), x.max(), 50).reshape(-1, 1)
ax1.scatter(x, yy, s=14, alpha=0.6, color="#0f8b8d")
ax1.plot(xx, reg.predict(xx), color="#c1121f", lw=2,
         label=f"y = {a:.3f} + {b:.3f}x, R² = {R2:.3f}")
ax1.plot(xx, xx.ravel() / d, color="#f77f00", lw=1.5, ls="--", label="Регрессия x по y")
ax1.set_title(f"Рис. 9. Ежедневные изменения: {Y_NAME} от {X_NAME}, %")
ax1.set_xlabel(f"{X_NAME}, %"); ax1.set_ylabel(f"{Y_NAME}, %")
ax1.grid(alpha=0.3); ax1.legend()
ax2.scatter(x, resid, s=14, alpha=0.6, color="#a8577e")
ax2.axhline(0, color="black", lw=1)
ax2.set_title("Рис. 10. Остатки регрессии (должны быть разбросаны вокруг нуля)")
ax2.set_xlabel(f"{X_NAME}, %"); ax2.set_ylabel("Остаток, %")
ax2.grid(alpha=0.3)
plt.tight_layout(); savefig("рис_9-10_регрессия")


# ======================================================================
# 11. Выгрузка в Excel (с формулами для проверки)
# ======================================================================

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
from openpyxl.utils.dataframe import dataframe_to_rows

FILE = os.path.join(OUT, f"курсы_ЦБ_{d0:%Y%m%d}_{d1:%Y%m%d}.xlsx")
wb = Workbook()

def put(ws, df, index=True):
    for row in dataframe_to_rows(df, index=index, header=True):
        ws.append(row)
    if index:                                  # убираем пустую строку под заголовком
        ws.delete_rows(2)

cols = list(rates.columns)
N = len(rates)
ws = wb.active; ws.title = "Курсы"
ws.append(["Дата"] + cols)
for dt_, row in rates.iterrows():
    ws.append([dt_.to_pydatetime()] + [float(v) for v in row.values])
for i in range(2, N + 2):
    ws[f"A{i}"].number_format = "DD.MM.YYYY"

# Лист «Проверка»: изменения курса и показатели формулами Excel
cx = get_column_letter(cols.index(X_NAME) + 2)
cy = get_column_letter(cols.index(Y_NAME) + 2)
ws = wb.create_sheet("Проверка")
ws.append(["Дата", "Дней", f"{X_NAME}, %", f"{Y_NAME}, %", "Средний курс на промежутке × дни"])
for i in range(3, N + 2):
    k = i - 1
    ws.append([f"=Курсы!A{i}", f"=Курсы!A{i}-Курсы!A{i-1}",
               f"=(Курсы!{cx}{i}/Курсы!{cx}{i-1}-1)*100",
               f"=(Курсы!{cy}{i}/Курсы!{cy}{i-1}-1)*100",
               f"=(Курсы!{cx}{i-1}+Курсы!{cx}{i})/2*B{k}"])
    ws[f"A{k}"].number_format = "DD.MM.YYYY"
    ws[f"B{k}"].number_format = "0"
last = N
ws["G1"], ws["H1"], ws["I1"] = "Показатель", "Excel", "Python"
checks = [
    (f"Хронолог. взвеш. средняя {X_NAME}", f"=SUM(E2:E{last})/SUM(B2:B{last})",
     means.loc["Хронологическая взвешенная (верная)", X_NAME]),
    (f"Среднее изменение {X_NAME}, %", f"=AVERAGE(C2:C{last})", ret[X_NAME].mean()),
    ("СКО несмещ. (СТАНДОТКЛОН)", f"=STDEV(C2:C{last})", ret[X_NAME].std()),
    ("СКО смещ. (СТАНДОТКЛОНП)", f"=STDEVP(C2:C{last})", ret[X_NAME].std(ddof=0)),
    ("r Пирсона (КОРРЕЛ)", f"=CORREL(C2:C{last},D2:D{last})", rr),
    ("Коэффициент b (НАКЛОН)", f"=SLOPE(D2:D{last},C2:C{last})", b),
    ("Свободный член a (ОТРЕЗОК)", f"=INTERCEPT(D2:D{last},C2:C{last})", a),
    ("R² (КВПИРСОН)", f"=RSQ(D2:D{last},C2:C{last})", R2),
]
for k, (name, f, v) in enumerate(checks, start=2):
    ws[f"G{k}"], ws[f"H{k}"], ws[f"I{k}"] = name, f, float(v)
ws.column_dimensions["E"].width = 22
ws.column_dimensions["G"].width = 34

for name, df in [("Метаданные", meta.round(4)), ("Средние", means.round(4)),
                 ("Динамика по месяцам", dyn.round(3)), ("Кварталы", q_pivot.round(3)),
                 ("Корзина", struct.round(2)), ("Вариация", var_tab.round(4)),
                 ("Три сигмы", sig.round(2)), ("Корреляции", cmp.round(3))]:
    put(wb.create_sheet(name), df)

for ws in wb.worksheets:
    ws.column_dimensions["A"].width = max(ws.column_dimensions["A"].width or 0, 16)
    for c in ws[1]:
        c.font = Font(bold=True)
wb.save(FILE)
print("\nСохранено:", FILE)



# ======================================================================
# 12. Выводы
# ======================================================================

tot = rates.iloc[-1] / rates.iloc[0] * 100 - 100
print(f"\n1. За период {d0:%d.%m.%Y}–{d1:%d.%m.%Y} рубль к валютам изменился так: "
      + ", ".join(f"{c} {tot[c]:+.2f} %" for c in rates.columns)
      + " (плюс значит, что валюта подорожала, а рубль ослаб).")
print(f"2. Средний курс {MAIN}: верная хронологическая взвешенная "
      f"{means.loc['Хронологическая взвешенная (верная)', MAIN]:.4f} руб., простая арифметическая "
      f"{means.loc['Арифметическая простая', MAIN]:.4f} руб. Разница возникает из-за выходных и праздников: "
      "между некоторыми датами проходит 3–4 дня, и такие курсы действуют дольше.")
print(f"3. Средний темп прироста {MAIN} {(k_mean - 1) * 100:+.2f} % в месяц (по средней геометрической).")
print(f"4. Самая изменчивая валюта по ежедневным изменениям: {var_tab['s (несмещ., ddof=1)'].idxmax()} "
      f"(σ = {var_tab['s (несмещ., ddof=1)'].max():.3f} %), самая спокойная: "
      f"{var_tab['s (несмещ., ddof=1)'].idxmin()} (σ = {var_tab['s (несмещ., ddof=1)'].min():.3f} %).")
share = len(out) / len(r) * 100
print(f"5. Изменения курса {MAIN}: асимметрия {r.skew():.2f}, эксцесс {r.kurt():.2f}; за пределами 3σ "
      f"{len(out)} из {len(r)} изменений ({share:.2f} % против 0,27 % у нормального закона)"
      + (", то есть резкие скачки бывают чаще, чем предсказывает колокол Гаусса." if share > 0.27 else "."))
best = cmp[names["pearson"]].abs().idxmax()
print(f"6. Сильнее всего связаны изменения пары {best} (r = {cmp.loc[best, names['pearson']]:.2f}). "
      f"Регрессия {Y_NAME} на {X_NAME}: b = {b:.2f}, R² = {R2:.2f}, то есть доллар объясняет "
      f"{R2 * 100:.0f} % ежедневных колебаний юаня.")
print(f"7. Бивалютная корзина изменилась на {basket.iloc[-1] / basket.iloc[0] * 100 - 100:+.2f} %; "
      f"вклад доллара {struct.loc['USD', 'Вклад в изменение корзины, п.п.']:+.2f} п.п., "
      f"евро {struct.loc['EUR', 'Вклад в изменение корзины, п.п.']:+.2f} п.п.")
print("8. Ограничения: это официальные курсы ЦБ на дату, а не биржевые; связь курсов "
      "не означает причинности, на все валюты действуют общие факторы (ключевая ставка, нефть).")
