"""
Модуль имитационной модели Монте-Карло для прогнозирования инфляции.
Реализует 4 сценария: base, optimistic, pessimistic, stress.
"""
import logging

import numpy as np
import pandas as pd
import xgboost as xgb

logger = logging.getLogger(__name__)

# Доступные сценарии
VALID_SCENARIOS = ("base", "optimistic", "pessimistic", "stress")


class MonteCarloSimulator:
    """
    Имитационная модель Монте-Карло для генерации прогнозных траекторий инфляции.

    Алгоритм:
    1. По историческим данным оцениваются mu и sigma изменений каждого признака.
    2. На каждой симуляции генерируются случайные траектории признаков.
    3. Рекурсивный прогноз XGBoost применяется к каждой траектории.
    4. Результат — массив (n_simulations, horizon) прогнозных значений.

    Parameters
    ----------
    model : xgb.XGBRegressor
        Обученная модель XGBoost.
    X_last : pd.Series
        Последняя наблюдаемая строка матрицы признаков.
    n_simulations : int
        Количество симуляций (по умолчанию 1000).
    random_state : int
        Зерно генератора случайных чисел.
    """

    def __init__(
        self,
        model: xgb.XGBRegressor,
        X_last: pd.Series,
        n_simulations: int = 1000,
        random_state: int = 42,
    ):
        self.model = model
        self.X_last = X_last.copy()
        self.n_simulations = n_simulations
        self.random_state = random_state
        np.random.seed(random_state)

    def estimate_volatility(self, df: pd.DataFrame, cols: list) -> dict:
        """
        Оценивает параметры нормального распределения месячных изменений признаков.

        Для каждого признака вычисляется:
        - mu: среднее процентное месячное изменение
        - sigma: стандартное отклонение процентного изменения

        Parameters
        ----------
        df : pd.DataFrame
            Исторические данные.
        cols : list
            Список колонок для оценки.

        Returns
        -------
        dict
            {col: {'mu': float, 'sigma': float}}
        """
        volatility = {}
        for col in cols:
            if col not in df.columns:
                logger.warning("Колонка '%s' не найдена при оценке волатильности", col)
                continue
            series = df[col].dropna()
            # Процентные изменения (pct_change), избегаем деление на ноль
            pct = series.pct_change().dropna()
            pct = pct.replace([np.inf, -np.inf], np.nan).dropna()
            mu    = float(pct.mean())
            sigma = float(pct.std())
            volatility[col] = {"mu": mu, "sigma": sigma}
            logger.info(
                "Волатильность '%s': mu=%.5f, sigma=%.5f", col, mu, sigma
            )
        return volatility

    def _apply_scenario_shocks(
        self,
        mu_dict: dict,
        scenario: str,
        step: int,
    ) -> dict:
        """
        Применяет сценарные шоки к параметрам mu.

        Parameters
        ----------
        mu_dict : dict
            Базовые mu для каждого признака.
        scenario : str
            Имя сценария.
        step : int
            Текущий шаг симуляции (0-based).

        Returns
        -------
        dict
            Скорректированные mu.
        """
        mu = mu_dict.copy()

        if scenario == "base":
            # Без изменений
            pass

        elif scenario == "optimistic":
            # Снижение ставки на 2 п.п./год
            if "key_rate" in mu:
                mu["key_rate"] -= 0.17 / 12
            # Укрепление рубля ~10% в год
            if "usd_rub" in mu:
                mu["usd_rub"] *= 0.991
            # Рост промпроизводства на 3%/год
            if "ipi" in mu:
                mu["ipi"] += 0.25

        elif scenario == "pessimistic":
            # Рост ставки на 3 п.п./год
            if "key_rate" in mu:
                mu["key_rate"] += 0.25 / 12
            # Ослабление рубля
            if "usd_rub" in mu:
                mu["usd_rub"] *= 1.012
            # Снижение цены нефти
            if "brent" in mu:
                mu["brent"] *= 0.979

        elif scenario == "stress":
            # В первые 2 месяца — девальвация 40%
            if step < 2:
                if "usd_rub" in mu:
                    mu["usd_rub"] *= 1.18
            # Далее — как base

        else:
            raise ValueError(
                f"Неизвестный сценарий '{scenario}'. "
                f"Доступные: {VALID_SCENARIOS}"
            )

        return mu

    def run(self, horizon: int = 12, scenario: str = "base") -> np.ndarray:
        """
        Запускает n_simulations симуляций Монте-Карло на horizon месяцев вперёд.

        Алгоритм каждой симуляции:
        1. Берёт последнее наблюдение X_last как стартовую точку.
        2. На каждом шаге генерирует случайные изменения признаков:
           x_t+1 = x_t * (1 + mu + sigma * N(0,1))
        3. Обновляет лаги в векторе признаков.
        4. Вызывает модель XGBoost для получения прогноза.

        Parameters
        ----------
        horizon : int
            Горизонт прогноза в месяцах.
        scenario : str
            Сценарий: 'base', 'optimistic', 'pessimistic', 'stress'.

        Returns
        -------
        np.ndarray
            Массив shape (n_simulations, horizon).
        """
        if scenario not in VALID_SCENARIOS:
            raise ValueError(f"Неизвестный сценарий '{scenario}'. Доступные: {VALID_SCENARIOS}")

        logger.info(
            "Запуск Монте-Карло: сценарий='%s', симуляций=%d, горизонт=%d мес.",
            scenario, self.n_simulations, horizon,
        )

        feature_names = list(self.X_last.index)

        # Определяем базовые признаки (оригинальные, без лагов и rolling)
        # Они нужны для генерации траекторий
        base_features = self._identify_base_features(feature_names)

        # Оцениваем волатильность по текущим значениям X_last
        # (используем значения самих признаков из X_last как proxy)
        vol_params = self._build_vol_params(base_features)

        results = np.zeros((self.n_simulations, horizon))

        for sim_idx in range(self.n_simulations):
            x_sim = self.X_last.copy()
            sim_trajectory = []

            # Текущие «уровни» базовых признаков (берём из X_last)
            current_levels = {
                feat: float(x_sim.get(feat, x_sim.get(f"{feat}_lag_1", 1.0)))
                for feat in base_features
            }

            for step in range(horizon):
                # Применяем сценарные шоки к mu
                mu_shocked = self._apply_scenario_shocks(
                    {f: vol_params[f]["mu"] for f in base_features if f in vol_params},
                    scenario=scenario,
                    step=step,
                )

                # Генерируем новые уровни признаков
                new_levels = {}
                for feat in base_features:
                    if feat not in vol_params:
                        new_levels[feat] = current_levels[feat]
                        continue
                    mu_f    = mu_shocked.get(feat, vol_params[feat]["mu"])
                    sigma_f = vol_params[feat]["sigma"]
                    noise   = np.random.normal(0, 1)
                    # Мультипликативная модель изменения
                    new_val = current_levels[feat] * (1 + mu_f + sigma_f * noise)
                    new_levels[feat] = new_val

                # Обновляем лаговые признаки в векторе x_sim
                x_sim = self._update_lags_in_vector(x_sim, feature_names, new_levels)

                # Прогноз модели
                y_hat = float(self.model.predict(x_sim.values.reshape(1, -1))[0])
                sim_trajectory.append(y_hat)

                # Обновляем лаги инфляции
                x_sim = self._update_inflation_lags(x_sim, feature_names, y_hat)
                current_levels = new_levels

            results[sim_idx] = sim_trajectory

        logger.info(
            "Монте-Карло завершён. Медиана на горизонте %d мес.: %.3f%%",
            horizon, float(np.median(results[:, -1])),
        )
        return results

    def _identify_base_features(self, feature_names: list) -> list:
        """Определяет список базовых признаков (без lag/ma/std суффиксов)."""
        base = []
        macro_cols = ["key_rate", "usd_rub", "m2", "unemployment", "brent", "ipi"]
        for col in macro_cols:
            if col in feature_names:
                base.append(col)
        return base

    def _build_vol_params(self, base_features: list) -> dict:
        """
        Строит параметры волатильности из X_last (приближённая оценка).
        Использует лаговые значения для оценки sigma.
        """
        vol = {}
        for feat in base_features:
            # Пробуем собрать ряд из лаговых значений
            lag_vals = []
            for lag_n in [1, 2, 3, 6]:
                lag_key = f"{feat}_lag_{lag_n}"
                if lag_key in self.X_last.index:
                    lag_vals.append(float(self.X_last[lag_key]))

            current_val = float(self.X_last.get(feat, 1.0))

            if len(lag_vals) >= 2:
                series = np.array([current_val] + lag_vals)
                pct_changes = np.diff(series) / (series[1:] + 1e-9)
                mu    = float(np.mean(pct_changes))
                sigma = float(np.std(pct_changes))
            else:
                # Fallback: нулевой дрейф, малая волатильность
                mu, sigma = 0.0, 0.01

            vol[feat] = {"mu": mu, "sigma": max(sigma, 0.001)}
        return vol

    def _update_lags_in_vector(
        self,
        x: pd.Series,
        feature_names: list,
        new_levels: dict,
    ) -> pd.Series:
        """Обновляет lag_1 значения базовых признаков в векторе признаков."""
        x = x.copy()
        for feat, new_val in new_levels.items():
            lag1_key = f"{feat}_lag_1"
            if lag1_key in x.index:
                # Сдвигаем лаги: lag_3 <- lag_2, lag_2 <- lag_1
                for lag_n in [3, 2]:
                    from_key = f"{feat}_lag_{lag_n - 1}"
                    to_key   = f"{feat}_lag_{lag_n}"
                    if from_key in x.index and to_key in x.index:
                        x[to_key] = x[from_key]
                x[lag1_key] = new_val
        return x

    def _update_inflation_lags(
        self,
        x: pd.Series,
        feature_names: list,
        y_hat: float,
    ) -> pd.Series:
        """Обновляет лаги инфляции после получения нового прогноза."""
        x = x.copy()
        if "inflation_lag_3" in x.index and "inflation_lag_2" in x.index:
            x["inflation_lag_3"] = x["inflation_lag_2"]
        if "inflation_lag_2" in x.index and "inflation_lag_1" in x.index:
            x["inflation_lag_2"] = x["inflation_lag_1"]
        if "inflation_lag_1" in x.index:
            x["inflation_lag_1"] = y_hat
        return x

    def summarize(self, simulations: np.ndarray) -> pd.DataFrame:
        """
        Вычисляет описательную статистику результатов симуляций.

        Parameters
        ----------
        simulations : np.ndarray
            Массив shape (n_simulations, horizon).

        Returns
        -------
        pd.DataFrame
            Датафрейм с колонками: [month, mean, median, std, p10, p90].
            p10/p90 — 10-й и 90-й перцентили (80% доверительный интервал).
        """
        horizon = simulations.shape[1]
        summary = pd.DataFrame({
            "month":  np.arange(1, horizon + 1),
            "mean":   np.mean(simulations, axis=0),
            "median": np.median(simulations, axis=0),
            "std":    np.std(simulations, axis=0),
            "p10":    np.percentile(simulations, 10, axis=0),
            "p90":    np.percentile(simulations, 90, axis=0),
        })
        summary = summary.round(4)
        return summary
