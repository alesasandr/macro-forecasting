"""
Модуль визуализации результатов прогнозирования инфляции.
Содержит функции для построения графиков прогнозов, важности признаков
и сравнения сценариев.
"""
import logging

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# Цветовая палитра для сценариев
SCENARIO_COLORS = {
    "base":        "#2196F3",  # синий
    "optimistic":  "#4CAF50",  # зелёный
    "pessimistic": "#FF9800",  # оранжевый
    "stress":      "#F44336",  # красный
}

SCENARIO_LABELS = {
    "base":        "Базовый",
    "optimistic":  "Оптимистичный",
    "pessimistic": "Пессимистичный",
    "stress":      "Стрессовый",
}

# Глобальные настройки стиля
plt.rcParams.update({
    "figure.dpi":        120,
    "axes.grid":         True,
    "grid.alpha":        0.35,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "font.family":       "DejaVu Sans",
})


def plot_forecast_with_ci(
    history: pd.Series,
    summary: pd.DataFrame,
    scenario: str,
    last_n_history: int = 36,
    figsize: tuple = (12, 5),
    save_path: str = None,
) -> plt.Figure:
    """
    Строит график прогноза инфляции с доверительным интервалом.

    Включает:
    - Синяя линия: исторические значения инфляции (последние last_n_history мес.)
    - Красная линия: медианный прогноз
    - Серая заливка: 80% доверительный интервал (p10—p90)
    - Вертикальная пунктирная линия: граница история/прогноз

    Parameters
    ----------
    history : pd.Series
        Исторические значения инфляции с DatetimeIndex.
    summary : pd.DataFrame
        Результат MonteCarloSimulator.summarize() с колонками
        [month, median, p10, p90].
    scenario : str
        Имя сценария для заголовка.
    last_n_history : int
        Сколько последних месяцев истории показывать на графике.
    figsize : tuple
        Размер фигуры.
    save_path : str, optional
        Путь для сохранения файла.

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    # --- Историческая часть ---
    hist_tail = history.iloc[-last_n_history:]
    ax.plot(
        hist_tail.index, hist_tail.values,
        color="#1565C0", linewidth=1.8,
        label="Фактическая инфляция", zorder=3,
    )

    # --- Прогнозная часть ---
    # Строим будущие даты от последней точки истории
    last_date = history.index[-1]
    horizon = len(summary)
    future_dates = pd.date_range(
        start=last_date + pd.DateOffset(months=1),
        periods=horizon,
        freq="MS",
    )

    median_vals = summary["median"].values
    p10_vals    = summary["p10"].values
    p90_vals    = summary["p90"].values

    color = SCENARIO_COLORS.get(scenario, "#E53935")

    # 80% доверительный интервал
    ax.fill_between(
        future_dates, p10_vals, p90_vals,
        color=color, alpha=0.20,
        label="80% ДИ (p10—p90)",
    )

    # Медианный прогноз
    ax.plot(
        future_dates, median_vals,
        color=color, linewidth=2.2, marker="o",
        markersize=4, label="Медианный прогноз",
        zorder=4,
    )

    # Точка соединения: последнее историческое значение
    ax.plot(
        [last_date, future_dates[0]],
        [history.iloc[-1], median_vals[0]],
        color=color, linewidth=2.2, linestyle="--", alpha=0.6,
    )

    # Вертикальная пунктирная линия
    ax.axvline(
        x=last_date, color="grey", linestyle="--",
        linewidth=1.2, alpha=0.7, label="Начало прогноза",
    )

    # Форматирование
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f%%"))

    scenario_label = SCENARIO_LABELS.get(scenario, scenario.capitalize())
    ax.set_title(
        f"Прогноз инфляции — сценарий «{scenario_label}»",
        fontsize=14, fontweight="bold", pad=12,
    )
    ax.set_xlabel("Дата", fontsize=11)
    ax.set_ylabel("Инфляция (% к пред. месяцу)", fontsize=11)
    ax.legend(loc="upper left", fontsize=9)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        logger.info("График сохранён: %s", save_path)

    return fig


def plot_feature_importance_shap(
    model,
    X_test: pd.DataFrame,
    top_n: int = 15,
    figsize: tuple = (10, 7),
    save_path: str = None,
) -> plt.Figure:
    """
    Строит SHAP summary plot для топ-N важных признаков.
    Использует shap.TreeExplainer.

    Parameters
    ----------
    model : xgb.XGBRegressor
        Обученная модель.
    X_test : pd.DataFrame
        Тестовая выборка (используется для расчёта SHAP-значений).
    top_n : int
        Количество признаков для отображения.
    figsize : tuple
    save_path : str, optional

    Returns
    -------
    plt.Figure
    """
    try:
        import shap
    except ImportError:
        logger.error("Библиотека shap не установлена. Выполните: pip install shap")
        raise

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # Сортируем признаки по средней абсолютной важности
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_indices = np.argsort(mean_abs_shap)[::-1][:top_n]
    top_features = X_test.columns[top_indices]

    fig, ax = plt.subplots(figsize=figsize)
    shap.summary_plot(
        shap_values[:, top_indices],
        X_test.iloc[:, top_indices],
        feature_names=list(top_features),
        plot_type="dot",
        show=False,
        plot_size=None,
    )
    ax = plt.gca()
    ax.set_title(
        f"SHAP: топ-{top_n} важных признаков",
        fontsize=13, fontweight="bold", pad=10,
    )
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        logger.info("SHAP-график сохранён: %s", save_path)

    return fig


def plot_scenario_comparison(
    summaries: dict,
    history: pd.Series = None,
    last_n_history: int = 24,
    figsize: tuple = (13, 6),
    save_path: str = None,
) -> plt.Figure:
    """
    Строит сравнительный график медианных прогнозов по всем сценариям.

    Parameters
    ----------
    summaries : dict
        {'base': df, 'optimistic': df, 'pessimistic': df, 'stress': df}
        Каждый df — результат MonteCarloSimulator.summarize().
    history : pd.Series, optional
        Исторические значения инфляции для отображения фона.
    last_n_history : int
        Сколько последних месяцев истории показывать.
    figsize : tuple
    save_path : str, optional

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Если есть история — показываем последние last_n_history месяцев
    if history is not None:
        hist_tail = history.iloc[-last_n_history:]
        ax.plot(
            hist_tail.index, hist_tail.values,
            color="#455A64", linewidth=1.6, linestyle="-",
            label="Фактическая инфляция", zorder=2,
        )
        last_date = history.index[-1]
        ax.axvline(
            x=last_date, color="grey", linestyle="--",
            linewidth=1.0, alpha=0.6,
        )

    # Строим медианы по сценариям
    for scenario, summary_df in summaries.items():
        color = SCENARIO_COLORS.get(scenario, "#888888")
        label = SCENARIO_LABELS.get(scenario, scenario)
        horizon = len(summary_df)

        if history is not None:
            last_date = history.index[-1]
            future_dates = pd.date_range(
                start=last_date + pd.DateOffset(months=1),
                periods=horizon, freq="MS",
            )
        else:
            future_dates = np.arange(1, horizon + 1)

        median_vals = summary_df["median"].values
        ax.plot(
            future_dates, median_vals,
            color=color, linewidth=2.2,
            label=label, zorder=3,
            marker="o", markersize=3.5,
        )

        # Лёгкая заливка ДИ для каждого сценария
        ax.fill_between(
            future_dates,
            summary_df["p10"].values,
            summary_df["p90"].values,
            color=color, alpha=0.08,
        )

    if history is not None:
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f%%"))
        ax.set_xlabel("Дата", fontsize=11)
    else:
        ax.set_xlabel("Месяц прогноза", fontsize=11)

    ax.set_title(
        "Сравнение прогнозов инфляции по сценариям",
        fontsize=14, fontweight="bold", pad=12,
    )
    ax.set_ylabel("Инфляция (% к пред. месяцу)", fontsize=11)
    ax.legend(loc="upper left", fontsize=10, framealpha=0.9)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        logger.info("Сравнительный график сохранён: %s", save_path)

    return fig


def plot_metrics_table(
    metrics: dict,
    figsize: tuple = (8, 3),
    save_path: str = None,
) -> plt.Figure:
    """
    Строит визуальную таблицу с метриками качества модели.

    Parameters
    ----------
    metrics : dict
        {'MAE': float, 'RMSE': float, 'MAPE': float, 'R2': float}
        или вложенный dict {горизонт: {метрика: значение}}.
    figsize : tuple
    save_path : str, optional

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")

    # Поддерживаем как простой dict, так и dict по горизонтам
    if isinstance(next(iter(metrics.values())), dict):
        # Вложенный: {горизонт: {метрика: значение}}
        horizons = sorted(metrics.keys())
        metric_names = list(next(iter(metrics.values())).keys())
        rows = []
        for h in horizons:
            row = [f"{h} мес."] + [
                f"{metrics[h][m]:.4f}" for m in metric_names
            ]
            rows.append(row)
        col_labels = ["Горизонт"] + metric_names
    else:
        # Простой dict
        metric_names = list(metrics.keys())
        rows = [["Тест"] + [f"{metrics[m]:.4f}" for m in metric_names]]
        col_labels = ["Выборка"] + metric_names

    table = ax.table(
        cellText=rows,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.4, 1.8)

    # Стилизация заголовков
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#1565C0")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#E3F2FD")
        else:
            cell.set_facecolor("#FAFAFA")
        cell.set_edgecolor("#CCCCCC")

    ax.set_title(
        "Метрики качества прогноза XGBoost",
        fontsize=13, fontweight="bold", pad=14,
    )
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        logger.info("Таблица метрик сохранена: %s", save_path)

    return fig


def plot_actual_vs_predicted(
    y_test: pd.Series,
    y_pred: np.ndarray,
    figsize: tuple = (12, 4),
    save_path: str = None,
) -> plt.Figure:
    """
    График фактических vs прогнозных значений на тестовой выборке.

    Parameters
    ----------
    y_test : pd.Series
    y_pred : np.ndarray
    figsize : tuple
    save_path : str, optional

    Returns
    -------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)

    ax.plot(y_test.index, y_test.values, color="#1565C0", linewidth=1.8,
            label="Факт", zorder=3)
    ax.plot(y_test.index, y_pred, color="#E53935", linewidth=1.8,
            linestyle="--", label="Прогноз XGBoost", zorder=3)

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f%%"))

    ax.set_title("Факт vs Прогноз на тестовой выборке", fontsize=13, fontweight="bold")
    ax.set_xlabel("Дата", fontsize=11)
    ax.set_ylabel("Инфляция (% к пред. месяцу)", fontsize=11)
    ax.legend(fontsize=10)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        logger.info("График факт/прогноз сохранён: %s", save_path)

    return fig
