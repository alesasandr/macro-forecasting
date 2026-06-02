"""
Модуль инженерии признаков для модели прогнозирования инфляции.
"""
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Класс для создания признаков на основе макроэкономических временных рядов.

    Включает:
    - Лаговые признаки
    - Скользящую статистику (среднее, стд)
    - Сезонные дамми-переменные
    - Индикаторы структурных сдвигов
    """

    def add_lags(
        self,
        df: pd.DataFrame,
        cols: list,
        lags: list = [1, 2, 3, 6, 12],
    ) -> pd.DataFrame:
        """
        Создаёт лаговые признаки для указанных колонок.
        Имена признаков: {col}_lag_{n}, например inflation_lag_1.

        Parameters
        ----------
        df : pd.DataFrame
            Исходный датафрейм с временными рядами.
        cols : list
            Список колонок, для которых создаются лаги.
        lags : list
            Список лаговых шагов в месяцах.

        Returns
        -------
        pd.DataFrame
            Датафрейм с добавленными лаговыми колонками.
        """
        df = df.copy()
        for col in cols:
            if col not in df.columns:
                logger.warning("Колонка '%s' не найдена, пропускаем лаги", col)
                continue
            for lag in lags:
                new_col = f"{col}_lag_{lag}"
                df[new_col] = df[col].shift(lag)
        logger.info(
            "Добавлены лаговые признаки: %d колонок × %d лагов",
            len(cols), len(lags),
        )
        return df

    def add_rolling_stats(
        self,
        df: pd.DataFrame,
        cols: list,
        windows: list = [3, 6],
    ) -> pd.DataFrame:
        """
        Добавляет скользящее среднее и стандартное отклонение.
        Имена: {col}_ma_{window}, {col}_std_{window}.

        Parameters
        ----------
        df : pd.DataFrame
            Исходный датафрейм.
        cols : list
            Список колонок.
        windows : list
            Размеры окон в месяцах.

        Returns
        -------
        pd.DataFrame
            Датафрейм со скользящей статистикой.
        """
        df = df.copy()
        for col in cols:
            if col not in df.columns:
                logger.warning("Колонка '%s' не найдена, пропускаем rolling stats", col)
                continue
            for w in windows:
                df[f"{col}_ma_{w}"] = df[col].rolling(window=w, min_periods=1).mean()
                df[f"{col}_std_{w}"] = df[col].rolling(window=w, min_periods=2).std()
        logger.info(
            "Добавлены rolling-признаки: %d колонок × %d окон",
            len(cols), len(windows),
        )
        return df

    def add_seasonal_dummies(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Добавляет квартальные дамми-переменные (Q1..Q4) и номер месяца.

        Parameters
        ----------
        df : pd.DataFrame
            Исходный датафрейм с DatetimeIndex.

        Returns
        -------
        pd.DataFrame
            Датафрейм с добавленными признаками сезонности.
        """
        df = df.copy()
        df["month"] = df.index.month
        quarter = df.index.quarter
        # Квартальные дамми (drop_first=False — все 4 квартала)
        for q in [1, 2, 3, 4]:
            df[f"Q{q}"] = (quarter == q).astype(int)
        logger.info("Добавлены сезонные признаки: month, Q1, Q2, Q3, Q4")
        return df

    def add_structural_break(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Добавляет бинарный признак structural_break = 1 для:
        - 2022-02-01 — 2022-12-01 (санкционный шок)
        - 2020-03-01 — 2020-12-01 (COVID-19)

        Parameters
        ----------
        df : pd.DataFrame
            Исходный датафрейм с DatetimeIndex.

        Returns
        -------
        pd.DataFrame
            Датафрейм с добавленным признаком structural_break.
        """
        df = df.copy()
        idx = df.index
        # Санкционный шок 2022 года
        sanctions_mask = (idx >= "2022-02-01") & (idx <= "2022-12-01")
        # Пандемия COVID-19
        covid_mask = (idx >= "2020-03-01") & (idx <= "2020-12-01")

        df["structural_break"] = 0
        df.loc[sanctions_mask, "structural_break"] = 1
        df.loc[covid_mask, "structural_break"] = 1

        n_breaks = df["structural_break"].sum()
        logger.info(
            "Добавлен признак structural_break: %d месяцев с шоками (COVID + санкции)",
            n_breaks,
        )
        return df

    def build_feature_matrix(self, df: pd.DataFrame) -> tuple:
        """
        Строит матрицу признаков X и вектор целевой переменной y.

        Последовательно применяет:
        1. add_lags (все колонки кроме inflation, лаги: 1,2,3,6,12)
        2. add_rolling_stats (все колонки кроме inflation, окна: 3,6)
        3. add_seasonal_dummies
        4. add_structural_break
        5. Добавляет лаги 1,2,3 для самой инфляции (авторегрессионные признаки)

        Удаляет строки с NaN, образовавшимися после лагов.
        Возвращает (X, y), где y = inflation.

        Parameters
        ----------
        df : pd.DataFrame
            Предобработанный датафрейм из MacroDataLoader.

        Returns
        -------
        tuple[pd.DataFrame, pd.Series]
            (X — матрица признаков, y — целевая переменная инфляции)
        """
        logger.info("Начало построения матрицы признаков...")
        result = df.copy()

        # Признаки-предикторы (все кроме целевой)
        predictor_cols = [c for c in df.columns if c != "inflation"]

        # 1. Лаги для предикторов
        result = self.add_lags(result, cols=predictor_cols, lags=[1, 2, 3, 6, 12])

        # 2. Авторегрессионные лаги инфляции (только небольшие)
        result = self.add_lags(result, cols=["inflation"], lags=[1, 2, 3])

        # 3. Скользящая статистика для предикторов
        result = self.add_rolling_stats(result, cols=predictor_cols, windows=[3, 6])

        # 4. Сезонность
        result = self.add_seasonal_dummies(result)

        # 5. Структурные сдвиги
        result = self.add_structural_break(result)

        # Удаляем строки с NaN (из-за лагов и rolling)
        n_before = len(result)
        result = result.dropna()
        n_dropped = n_before - len(result)
        logger.info("Удалено %d строк с NaN после создания признаков", n_dropped)

        # Целевая переменная — текущая инфляция
        y = result["inflation"]
        # Матрица признаков — всё кроме текущей инфляции
        X = result.drop(columns=["inflation"])

        logger.info(
            "Матрица признаков: %d строк × %d признаков, период %s — %s",
            len(X), len(X.columns),
            X.index[0].strftime("%Y-%m"),
            X.index[-1].strftime("%Y-%m"),
        )
        return X, y
