"""
Генератор синтетических макроэкономических данных для отладки.

Генерирует реалистичные данные за 2010–2024 (180 месяцев):
- Инфляция: базовый уровень 0.4–0.8%/мес. с шоками в 2014, 2020, 2022 гг.
- Ключевая ставка: коррелирует с инфляцией с лагом 1–2 месяца
- Курс USD/RUB: трендовый рост с волатильностью, скачки в 2014, 2022 гг.
- Денежная масса M2: монотонный рост ~15%/год
- Безработица: умеренные колебания 4–7%
- Нефть Brent: стохастический ряд со скачками
- ИПП: сезонные колебания вокруг нуля

Сохраняет CSV в data/raw/.
Запуск: python data/generate_sample_data.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

# Воспроизводимость
np.random.seed(42)

# Пути
SCRIPT_DIR  = Path(__file__).parent
OUTPUT_DIR  = SCRIPT_DIR / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Период: январь 2010 — декабрь 2024
dates = pd.date_range(start="2010-01-01", end="2024-12-01", freq="MS")
n = len(dates)
print(f"Генерация данных: {n} точек ({dates[0].strftime('%Y-%m')} — {dates[-1].strftime('%Y-%m')})")


# ── Вспомогательные функции ────────────────────────────────────────────────────

def make_shock_mask(dates, start: str, end: str) -> np.ndarray:
    """Возвращает булев массив True в периоде [start, end]."""
    idx = pd.DatetimeIndex(dates)
    return (idx >= start) & (idx <= end)


def add_shock(series: np.ndarray, dates, start: str, end: str, magnitude: float) -> np.ndarray:
    """Добавляет аддитивный шок на указанный период с линейным затуханием."""
    mask = make_shock_mask(dates, start, end)
    shock_len = mask.sum()
    if shock_len == 0:
        return series
    # Нарастание в первой трети, пик в середине, затухание
    ramp = np.concatenate([
        np.linspace(0, magnitude, shock_len // 3 + 1),
        np.full(shock_len - 2 * (shock_len // 3 + 1), magnitude),
        np.linspace(magnitude, 0, shock_len // 3 + 1),
    ])[:shock_len]
    result = series.copy()
    result[mask] += ramp
    return result


# ── 1. Инфляция (% к предыдущему месяцу) ─────────────────────────────────────

# Базовый уровень + сезонность (выше зимой/весной)
month_of_year = np.array([d.month for d in dates])
seasonal = 0.15 * np.sin(2 * np.pi * (month_of_year - 3) / 12)

base_inflation = 0.55 + seasonal + np.random.normal(0, 0.12, n)

# Шок 2014 (девальвация рубля)
base_inflation = add_shock(base_inflation, dates, "2014-10-01", "2015-04-01", magnitude=1.4)
# Шок COVID-19
base_inflation = add_shock(base_inflation, dates, "2020-03-01", "2020-08-01", magnitude=0.5)
# Шок 2022 (санкции + девальвация)
base_inflation = add_shock(base_inflation, dates, "2022-02-01", "2022-10-01", magnitude=1.8)

# Ограничиваем: дефляции редки в России, но возможны
base_inflation = np.clip(base_inflation, -0.3, 4.5)
inflation = base_inflation


# ── 2. Ключевая ставка (% годовых) ───────────────────────────────────────────

# Базовая ставка + реакция на инфляцию с лагом 2 мес.
key_rate = np.zeros(n)
key_rate[0] = 8.25  # стартовое значение
infl_lag2 = np.concatenate([[inflation[0], inflation[0]], inflation[:-2]])

for i in range(1, n):
    # ЦБ реагирует на инфляцию: если инфляция выше 0.6, ставку повышают
    infl_signal = infl_lag2[i] - 0.6
    reaction = 0.35 * infl_signal
    noise = np.random.normal(0, 0.15)
    # Инерция: ставка меняется плавно
    key_rate[i] = 0.92 * key_rate[i - 1] + 0.08 * (7.0 + 8 * reaction) + noise

# Ограничиваем реалистичным диапазоном
key_rate = np.clip(key_rate, 2.0, 22.0)
# Шоки
key_rate_series = key_rate.copy()
mask_2022 = make_shock_mask(dates, "2022-02-01", "2022-06-01")
key_rate_series[mask_2022] = np.linspace(key_rate[mask_2022][0], 20.0, mask_2022.sum())


# ── 3. Курс USD/RUB ──────────────────────────────────────────────────────────

usd_rub = np.zeros(n)
usd_rub[0] = 30.5  # старт 2010

for i in range(1, n):
    trend = 0.002    # ~0.2%/мес. в реальном выражении
    vol   = 0.008
    shock = 0.0
    usd_rub[i] = usd_rub[i - 1] * (1 + trend + vol * np.random.normal())

# Шок 2014 (резкий скачок ~80%: с 37 до 67)
mask_2014 = make_shock_mask(dates, "2014-10-01", "2014-12-01")
if mask_2014.any():
    start_idx = np.where(mask_2014)[0][0]
    usd_rub[mask_2014] = np.linspace(usd_rub[start_idx], usd_rub[start_idx] * 1.85, mask_2014.sum())
    # После шока — постепенная нормализация
    mask_post_2014 = make_shock_mask(dates, "2015-01-01", "2015-06-01")
    if mask_post_2014.any():
        end_idx = np.where(mask_2014)[0][-1]
        s_idx  = np.where(mask_post_2014)[0][0]
        usd_rub[mask_post_2014] = np.linspace(usd_rub[end_idx], usd_rub[end_idx] * 0.82, mask_post_2014.sum())

# Шок 2022 (с ~75 до ~120)
mask_2022_fx = make_shock_mask(dates, "2022-02-01", "2022-04-01")
if mask_2022_fx.any():
    s = np.where(mask_2022_fx)[0][0]
    usd_rub[mask_2022_fx] = np.linspace(usd_rub[s], usd_rub[s] * 1.60, mask_2022_fx.sum())
    mask_norm = make_shock_mask(dates, "2022-05-01", "2022-09-01")
    if mask_norm.any():
        e = np.where(mask_2022_fx)[0][-1]
        usd_rub[mask_norm] = np.linspace(usd_rub[e], usd_rub[e] * 0.55, mask_norm.sum())

usd_rub = np.clip(usd_rub, 25.0, 130.0)


# ── 4. Денежная масса M2 (млрд руб.) ─────────────────────────────────────────

m2 = np.zeros(n)
m2[0] = 15_700.0  # январь 2010 (млрд руб.)

for i in range(1, n):
    growth = 0.012 + np.random.normal(0, 0.003)  # ~14%/год ± волатильность
    m2[i] = m2[i - 1] * (1 + growth)


# ── 5. Уровень безработицы (%) ───────────────────────────────────────────────

unemployment = np.zeros(n)
unemployment[0] = 8.2  # январь 2010

for i in range(1, n):
    # Плавное снижение с 8% до 4.2%, сезонность
    long_run = 8.2 - 0.02 * i / 12  # долгосрочный тренд
    seasonal_u = 0.3 * np.sin(2 * np.pi * month_of_year[i] / 12 + np.pi)
    unemployment[i] = 0.85 * unemployment[i - 1] + 0.15 * long_run + seasonal_u + np.random.normal(0, 0.12)

# Шок COVID-19 (рост безработицы)
mask_covid = make_shock_mask(dates, "2020-04-01", "2020-10-01")
unemployment[mask_covid] += np.random.normal(0.8, 0.1, mask_covid.sum())
unemployment = np.clip(unemployment, 3.0, 10.0)


# ── 6. Нефть Brent (долл./барр.) ─────────────────────────────────────────────

brent = np.zeros(n)
brent[0] = 79.0  # январь 2010

for i in range(1, n):
    # Mean-reverting процесс вокруг $65
    mean_level = 65.0
    speed = 0.04
    vol_b = 0.05
    brent[i] = brent[i - 1] + speed * (mean_level - brent[i - 1]) + vol_b * brent[i - 1] * np.random.normal()

# Обвал нефти 2014–2015 (с $110 до $35)
mask_oil_2014 = make_shock_mask(dates, "2014-07-01", "2016-01-01")
if mask_oil_2014.any():
    s = np.where(mask_oil_2014)[0][0]
    drop = np.linspace(0, -50, mask_oil_2014.sum())
    brent[mask_oil_2014] = np.clip(brent[mask_oil_2014] + drop, 20, 120)

# COVID-19: нефть упала до $20
mask_covid_oil = make_shock_mask(dates, "2020-03-01", "2020-05-01")
if mask_covid_oil.any():
    s = np.where(mask_covid_oil)[0][0]
    brent[mask_covid_oil] = np.linspace(brent[s], 20.0, mask_covid_oil.sum())
    mask_rec = make_shock_mask(dates, "2020-06-01", "2021-03-01")
    if mask_rec.any():
        e = np.where(mask_covid_oil)[0][-1]
        brent[mask_rec] = np.linspace(brent[e], 65.0, mask_rec.sum())

# 2022: рост до $120 и снижение
mask_oil_2022 = make_shock_mask(dates, "2022-02-01", "2022-06-01")
if mask_oil_2022.any():
    s = np.where(mask_oil_2022)[0][0]
    brent[mask_oil_2022] = np.linspace(brent[s], 115.0, mask_oil_2022.sum())
    mask_fall = make_shock_mask(dates, "2022-07-01", "2022-12-01")
    if mask_fall.any():
        brent[mask_fall] = np.linspace(115.0, 75.0, mask_fall.sum())

brent = np.clip(brent, 15.0, 135.0)


# ── 7. Индекс промышленного производства (% к предыдущему месяцу) ────────────

ipi = np.zeros(n)
seasonal_ipi = 1.5 * np.sin(2 * np.pi * (month_of_year - 1) / 12)

for i in range(n):
    ipi[i] = 0.3 + seasonal_ipi[i] + np.random.normal(0, 0.8)

# Негативные шоки
mask_covid_ipi = make_shock_mask(dates, "2020-03-01", "2020-06-01")
ipi[mask_covid_ipi] -= np.linspace(0, 3.5, mask_covid_ipi.sum())
mask_2022_ipi = make_shock_mask(dates, "2022-03-01", "2022-08-01")
ipi[mask_2022_ipi] -= np.linspace(0, 2.0, mask_2022_ipi.sum())
ipi = np.clip(ipi, -6.0, 6.0)


# ── Сохранение CSV ────────────────────────────────────────────────────────────

datasets = {
    "inflation.csv":    inflation,
    "key_rate.csv":     key_rate_series,
    "usd_rub.csv":      usd_rub,
    "m2.csv":           m2,
    "unemployment.csv": unemployment,
    "brent.csv":        brent,
    "ipi.csv":          ipi,
}

for filename, values in datasets.items():
    df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "value": np.round(values, 4)})
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=False)
    print(f"  Сохранён: {path}  (строк: {len(df)}, мин={values.min():.2f}, макс={values.max():.2f})")

print("\nГенерация завершена. Файлы в data/raw/")
