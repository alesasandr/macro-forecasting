"""
Модуль загрузки и предобработки макроэкономических данных.
Источники: Росстат, Банк России, EIA.
"""
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

# Настройка логирования
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Корневая директория проекта
PROJECT_ROOT = Path(__file__).parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"

# Словарь: имя колонки -> имя файла CSV
CSV_FILES = {
    "inflation":    "inflation.csv",
    "key_rate":     "key_rate.csv",
    "usd_rub":      "usd_rub.csv",
    "m2":           "m2.csv",
    "unemployment": "unemployment.csv",
    "brent":        "brent.csv",
    "ipi":          "ipi.csv",
}


class MacroDataLoader:
    """
    Загрузчик макроэкономических данных из CSV-файлов.

    Ожидаемый формат каждого CSV:
        date,value
        2010-01-01,8.8
        ...
    """

    def __init__(self, data_dir: str | Path = DATA_RAW):
        self.data_dir = Path(data_dir)

    def load_all(self) -> pd.DataFrame:
        """
        Загружает все CSV, объединяет по дате в один DataFrame.
        Индекс — DatetimeIndex с monthly frequency (MS).
        Возвращает DataFrame с колонками:
        [inflation, key_rate, usd_rub, m2, unemployment, brent, ipi].
        """
        frames = {}
        for col_name, filename in CSV_FILES.items():
            filepath = self.data_dir / filename
            if not filepath.exists():
                raise FileNotFoundError(
                    f"Файл не найден: {filepath}. "
                    "Запустите data/generate_sample_data.py для генерации тестовых данных."
                )
            df_raw = pd.read_csv(filepath, parse_dates=["date"], index_col="date")
            df_raw.index = pd.DatetimeIndex(df_raw.index)
            frames[col_name] = df_raw["value"]
            logger.info("Загружен файл %s: %d строк", filename, len(df_raw))

        # Объединяем все ряды в один DataFrame по внешнему объединению
        combined = pd.DataFrame(frames)
        combined.index = pd.DatetimeIndex(combined.index)
        combined = combined.sort_index()

        # Устанавливаем месячную частоту (Month Start)
        combined = combined.asfreq("MS")

        logger.info(
            "Итоговый датасет: %d строк, %d колонок, период %s — %s",
            len(combined),
            len(combined.columns),
            combined.index[0].strftime("%Y-%m"),
            combined.index[-1].strftime("%Y-%m"),
        )
        return combined

    def handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Обрабатывает пропущенные значения:
        1. Линейная интерполяция (до 3 последовательных пропусков).
        2. Forward fill для оставшихся пропусков.
        Логирует количество заполненных значений по каждой колонке.
        """
        df = df.copy()
        missing_before = df.isna().sum()

        # Шаг 1: линейная интерполяция (не более 3 месяцев подряд)
        df = df.interpolate(method="linear", limit=3, limit_direction="forward")
        missing_after_interp = df.isna().sum()

        # Шаг 2: forward fill для оставшихся пропусков
        df = df.ffill()
        missing_after_ffill = df.isna().sum()

        for col in df.columns:
            filled_by_interp = missing_before[col] - missing_after_interp[col]
            filled_by_ffill = missing_after_interp[col] - missing_after_ffill[col]
            if missing_before[col] > 0:
                logger.info(
                    "Колонка '%s': интерполяция заполнила %d, ffill заполнил %d значений",
                    col, filled_by_interp, filled_by_ffill,
                )

        return df

    def remove_outliers(self, df: pd.DataFrame, method: str = "iqr") -> pd.DataFrame:
        """
        Удаляет выбросы методом IQR (clip, не удаление строк).
        Значения за пределами [Q1 - 1.5*IQR, Q3 + 1.5*IQR] заменяются граничными.
        Не применяется к целевой переменной 'inflation'.
        """
        if method != "iqr":
            raise ValueError(f"Метод '{method}' не поддерживается. Используйте 'iqr'.")

        df = df.copy()
        # Обрабатываем все колонки, кроме инфляции (целевая переменная)
        cols_to_process = [c for c in df.columns if c != "inflation"]

        for col in cols_to_process:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            n_outliers = ((df[col] < lower) | (df[col] > upper)).sum()
            if n_outliers > 0:
                logger.info(
                    "Колонка '%s': обнаружено %d выбросов, clip в [%.4f, %.4f]",
                    col, n_outliers, lower, upper,
                )
            df[col] = df[col].clip(lower=lower, upper=upper)

        return df

    def check_stationarity(self, df: pd.DataFrame) -> dict:
        """
        Тест Дики-Фуллера (ADF) для каждой колонки.
        Возвращает словарь {колонка: {'stationary': bool, 'p_value': float}}.
        """
        results = {}
        for col in df.columns:
            series = df[col].dropna()
            try:
                adf_result = adfuller(series, autolag="AIC")
                p_value = float(adf_result[1])
                stationary = p_value < 0.05
                results[col] = {"stationary": stationary, "p_value": round(p_value, 4)}
                status = "стационарный" if stationary else "нестационарный"
                logger.info(
                    "ADF тест '%s': p=%.4f — %s", col, p_value, status
                )
            except Exception as exc:
                logger.warning("Ошибка ADF теста для '%s': %s", col, exc)
                results[col] = {"stationary": None, "p_value": None}

        return results
