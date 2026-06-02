"""
Модуль обучения и оценки модели XGBoost для прогнозирования инфляции.
"""
import logging
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

optuna.logging.set_verbosity(optuna.logging.WARNING)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


class InflationForecaster:
    """
    Прогнозирование инфляции с помощью XGBoost.

    Поддерживает:
    - Временное разбиение train/test (без data leakage)
    - Оптимизацию гиперпараметров через Optuna + TimeSeriesSplit
    - Рекурсивный прогноз на произвольный горизонт
    - Оценку качества по MAE, RMSE, MAPE, R²
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model: xgb.XGBRegressor | None = None
        self.feature_names: list | None = None

    def train_test_split_temporal(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        test_start: str = "2022-01-01",
    ) -> tuple:
        """
        Разбивает данные по времени (не случайно).
        train: всё до test_start.
        test:  от test_start до конца.

        Parameters
        ----------
        X : pd.DataFrame
            Матрица признаков с DatetimeIndex.
        y : pd.Series
            Целевая переменная с DatetimeIndex.
        test_start : str
            Дата начала тестовой выборки.

        Returns
        -------
        tuple (X_train, X_test, y_train, y_test)
        """
        split_date = pd.Timestamp(test_start)
        X_train = X[X.index < split_date]
        X_test  = X[X.index >= split_date]
        y_train = y[y.index < split_date]
        y_test  = y[y.index >= split_date]

        logger.info(
            "Разбивка: train %s—%s (%d строк), test %s—%s (%d строк)",
            X_train.index[0].strftime("%Y-%m"), X_train.index[-1].strftime("%Y-%m"), len(X_train),
            X_test.index[0].strftime("%Y-%m"),  X_test.index[-1].strftime("%Y-%m"),  len(X_test),
        )
        return X_train, X_test, y_train, y_test

    def optimize_hyperparams(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        n_trials: int = 100,
    ) -> dict:
        """
        Подбор гиперпараметров XGBoost с помощью Optuna и TimeSeriesSplit.
        Метрика оптимизации: RMSE на кросс-валидации.

        Parameters
        ----------
        X_train : pd.DataFrame
        y_train : pd.Series
        n_trials : int
            Количество итераций Optuna.

        Returns
        -------
        dict
            Лучшие гиперпараметры.
        """
        tscv = TimeSeriesSplit(n_splits=5)

        def objective(trial: optuna.Trial) -> float:
            params = {
                "n_estimators":      trial.suggest_int("n_estimators", 100, 1000),
                "max_depth":         trial.suggest_int("max_depth", 2, 6),
                "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "reg_lambda":        trial.suggest_float("reg_lambda", 0.1, 10.0, log=True),
                "reg_alpha":         trial.suggest_float("reg_alpha", 0.0, 5.0),
                "random_state":      self.random_state,
                "verbosity":         0,
                "tree_method":       "hist",
            }

            rmse_scores = []
            X_arr = X_train.values
            y_arr = y_train.values

            for train_idx, val_idx in tscv.split(X_arr):
                X_tr, X_val = X_arr[train_idx], X_arr[val_idx]
                y_tr, y_val = y_arr[train_idx], y_arr[val_idx]

                model = xgb.XGBRegressor(**params)
                model.fit(
                    X_tr, y_tr,
                    eval_set=[(X_val, y_val)],
                    verbose=False,
                )
                pred = model.predict(X_val)
                rmse = np.sqrt(mean_squared_error(y_val, pred))
                rmse_scores.append(rmse)

            return float(np.mean(rmse_scores))

        logger.info("Запуск Optuna: %d итераций, TimeSeriesSplit(n_splits=5)...", n_trials)
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
        )
        study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

        best = study.best_params
        logger.info("Лучшие параметры: %s | RMSE=%.4f", best, study.best_value)
        return best

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        params: dict,
    ) -> xgb.XGBRegressor:
        """
        Обучает XGBRegressor с early stopping на последних 20% обучающих данных.

        Parameters
        ----------
        X_train : pd.DataFrame
        y_train : pd.Series
        params : dict
            Гиперпараметры модели.

        Returns
        -------
        xgb.XGBRegressor
        """
        # Разбивка train на train/val (последние 20% для early stopping)
        val_size = max(int(len(X_train) * 0.2), 1)
        X_tr = X_train.iloc[:-val_size]
        y_tr = y_train.iloc[:-val_size]
        X_val = X_train.iloc[-val_size:]
        y_val = y_train.iloc[-val_size:]

        model_params = {
            **params,
            "random_state": self.random_state,
            "verbosity": 0,
            "tree_method": "hist",
            "early_stopping_rounds": 50,
        }

        model = xgb.XGBRegressor(**model_params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        self.model = model
        self.feature_names = list(X_train.columns)
        logger.info(
            "Модель обучена: %d деревьев (best_iteration=%s)",
            model.n_estimators,
            getattr(model, "best_iteration", "N/A"),
        )
        return model

    def evaluate(
        self,
        model: xgb.XGBRegressor,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> dict:
        """
        Рассчитывает метрики качества прогноза: MAE, RMSE, MAPE, R².

        Parameters
        ----------
        model : xgb.XGBRegressor
        X_test : pd.DataFrame
        y_test : pd.Series

        Returns
        -------
        dict
            {'MAE': ..., 'RMSE': ..., 'MAPE': ..., 'R2': ...}
        """
        y_pred = model.predict(X_test)
        y_true = y_test.values

        mae  = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        # MAPE: избегаем деление на ноль
        mask = y_true != 0
        mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
        r2   = r2_score(y_true, y_pred)

        metrics = {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "MAPE": round(mape, 2), "R2": round(r2, 4)}

        # Выводим красивую таблицу в лог
        logger.info("=" * 40)
        logger.info("МЕТРИКИ КАЧЕСТВА МОДЕЛИ")
        logger.info("=" * 40)
        for name, val in metrics.items():
            unit = "%" if name == "MAPE" else ""
            logger.info("  %-6s = %.4f%s", name, val, unit)
        logger.info("=" * 40)
        return metrics

    def recursive_forecast(
        self,
        model: xgb.XGBRegressor,
        X_last: pd.Series,
        horizon: int = 6,
    ) -> list:
        """
        Рекурсивный прогноз на horizon месяцев вперёд.

        На каждом шаге:
        1. Получает прогноз ŷ_t+1
        2. Обновляет лаговые признаки inflation_lag_* (сдвиг на 1)
        3. Повторяет для следующего шага

        Parameters
        ----------
        model : xgb.XGBRegressor
        X_last : pd.Series
            Последняя строка матрицы признаков.
        horizon : int
            Горизонт прогноза в месяцах.

        Returns
        -------
        list
            Список прогнозных значений инфляции.
        """
        forecasts = []
        x_current = X_last.copy()
        feature_names = list(x_current.index)

        for step in range(horizon):
            # Прогноз на текущем шаге
            x_arr = x_current.values.reshape(1, -1)
            y_hat = float(model.predict(x_arr)[0])
            forecasts.append(y_hat)

            # Обновляем лаговые признаки инфляции:
            # lag_3 <- lag_2, lag_2 <- lag_1, lag_1 <- y_hat
            lag_cols = {
                name: i
                for i, name in enumerate(feature_names)
                if name.startswith("inflation_lag_")
            }
            # Сортируем по номеру лага (убывание)
            sorted_lags = sorted(
                lag_cols.items(),
                key=lambda item: int(item[0].split("_")[-1]),
                reverse=True,
            )
            for j in range(1, len(sorted_lags)):
                curr_name, curr_idx = sorted_lags[j - 1]  # бо́льший лаг
                prev_name, prev_idx = sorted_lags[j]       # меньший лаг
                x_current.iloc[curr_idx] = x_current.iloc[prev_idx]

            # Устанавливаем inflation_lag_1 = y_hat
            if "inflation_lag_1" in feature_names:
                x_current["inflation_lag_1"] = y_hat

            logger.debug("Шаг %d: прогноз инфляции = %.4f%%", step + 1, y_hat)

        logger.info("Рекурсивный прогноз на %d мес.: %s", horizon, [round(v, 3) for v in forecasts])
        return forecasts

    def save_model(self, path: str | Path = None) -> Path:
        """
        Сохраняет обученную модель в JSON-формате.

        Parameters
        ----------
        path : str or Path, optional
            Путь для сохранения. По умолчанию models/xgboost_inflation.json.

        Returns
        -------
        Path
            Путь к сохранённому файлу.
        """
        if self.model is None:
            raise RuntimeError("Модель ещё не обучена. Вызовите train() сначала.")
        if path is None:
            MODELS_DIR.mkdir(exist_ok=True)
            path = MODELS_DIR / "xgboost_inflation.json"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path))
        logger.info("Модель сохранена: %s", path)
        return path

    def load_model(self, path: str | Path) -> xgb.XGBRegressor:
        """
        Загружает модель из JSON-файла.

        Parameters
        ----------
        path : str or Path

        Returns
        -------
        xgb.XGBRegressor
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Файл модели не найден: {path}")
        model = xgb.XGBRegressor()
        model.load_model(str(path))
        self.model = model
        logger.info("Модель загружена: %s", path)
        return model
