from __future__ import annotations

import warnings
from itertools import product
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX


def build_hourly_medians(
    df: pl.DataFrame,
    metric_cols: Sequence[str],
    time_col: str = "dtime",
) -> pl.DataFrame:
    return (
        df.sort(time_col)
        .group_by_dynamic(time_col, every="1h")
        .agg(*(pl.col(col).median().alias(f"{col}_median") for col in metric_cols))
        .drop_nulls()
        .sort(time_col)
    )


def plot_series_autocorrelation(
    ts_hourly: pl.DataFrame,
    metric_cols: Sequence[str],
    metric_labels: Mapping[str, str],
    lags: int = 48,
) -> plt.Figure:
    row_count = len(metric_cols)
    fig, axes = plt.subplots(row_count, 2, figsize=(14, 3.6 * row_count), squeeze=False)

    for row_index, col_name in enumerate(metric_cols):
        values = ts_hourly[col_name].drop_nulls().to_numpy()
        local_lags = min(lags, max(1, len(values) // 2 - 1))

        plot_acf(values, lags=local_lags, ax=axes[row_index, 0], zero=False)
        plot_pacf(
            values, lags=local_lags, ax=axes[row_index, 1], zero=False, method="ywm"
        )

        axes[row_index, 0].set_title(f"{metric_labels[col_name]} - ACF")
        axes[row_index, 1].set_title(f"{metric_labels[col_name]} - PACF")

    fig.tight_layout()
    return fig


def plot_hourly_series(
    ts_hourly: pl.DataFrame,
    metric_labels: Mapping[str, str],
) -> object:
    metric_keys = list(metric_labels.keys())
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[metric_labels[key] for key in metric_keys],
    )

    for index, metric_key in enumerate(metric_keys):
        row = index // 2 + 1
        col_position = index % 2 + 1
        fig.add_trace(
            go.Scatter(
                x=ts_hourly["dtime"].to_list(),
                y=ts_hourly[metric_key].to_list(),
                mode="lines",
                name=metric_labels[metric_key],
                line=dict(width=2),
                showlegend=False,
            ),
            row=row,
            col=col_position,
        )

    fig.update_layout(
        title="Hourly median traffic series",
        width=1300,
        height=650,
    )
    fig.update_yaxes(title_text="GB")
    return fig


def plot_hourly_correlation(
    ts_hourly: pl.DataFrame,
    metric_cols: Sequence[str],
    metric_labels: Mapping[str, str],
) -> object:
    corr_df = ts_hourly.select(metric_cols).corr()
    corr_values = corr_df.to_numpy()
    labels = [metric_labels[col_name] for col_name in metric_cols]

    fig = go.Figure(
        data=go.Heatmap(
            z=corr_values,
            x=labels,
            y=labels,
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            text=[[f"{value:.2f}" for value in row] for row in corr_values],
            texttemplate="%{text}",
        )
    )
    fig.update_layout(
        title="Correlation matrix for hourly medians",
        width=850,
        height=700,
    )
    return fig


def _format_sarima_name(
    order: tuple[int, int, int], seasonal_order: tuple[int, int, int, int]
) -> str:
    return f"SARIMA{order}x{seasonal_order}"


def fit_sarima_grid(
    ts_hourly: pl.DataFrame,
    metric_cols: Sequence[str],
    metric_labels: Mapping[str, str],
    candidate_orders: Sequence[tuple[int, int, int]] | None = None,
    candidate_seasonal_orders: Sequence[tuple[int, int, int, int]] | None = None,
    trend: str = "c",
) -> tuple[pl.DataFrame, dict[tuple[str, str], object], pl.DataFrame]:
    if candidate_orders is None:
        candidate_orders = ((1, 0, 1), (2, 0, 1), (1, 1, 1), (2, 1, 1))
    if candidate_seasonal_orders is None:
        candidate_seasonal_orders = ((0, 1, 1, 24), (1, 0, 1, 24), (1, 1, 1, 24))

    fit_rows: list[dict[str, object]] = []
    fit_payload: dict[tuple[str, str], object] = {}

    for col_name in metric_cols:
        values = ts_hourly[col_name].to_numpy()
        for order, seasonal_order in product(
            candidate_orders, candidate_seasonal_orders
        ):
            model_name = _format_sarima_name(order, seasonal_order)

            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore")
                    fitted = SARIMAX(
                        values,
                        order=order,
                        seasonal_order=seasonal_order,
                        trend=trend,
                        enforce_stationarity=False,
                        enforce_invertibility=False,
                    ).fit(disp=False)

                fit_rows.append(
                    {
                        "metric": metric_labels[col_name],
                        "model": model_name,
                        "order": str(order),
                        "seasonal_order": str(seasonal_order),
                        "aic": float(fitted.aic),
                        "bic": float(fitted.bic),
                    }
                )
                fit_payload[(col_name, model_name)] = fitted
            except (
                Exception
            ) as exc:  # pragma: no cover - model search can fail for some orders
                fit_rows.append(
                    {
                        "metric": metric_labels[col_name],
                        "model": model_name,
                        "order": str(order),
                        "seasonal_order": str(seasonal_order),
                        "aic": None,
                        "bic": None,
                        "error": str(exc),
                    }
                )

    fit_results = pl.DataFrame(fit_rows).sort(["metric", "aic"])
    best_models = (
        fit_results.filter(pl.col("aic").is_not_null())
        .sort(["metric", "aic"])
        .group_by("metric")
        .first()
        .sort("metric")
    )

    return fit_results, fit_payload, best_models


def plot_model_fits(
    ts_hourly: pl.DataFrame,
    best_models: pl.DataFrame,
    fit_payload: Mapping[tuple[str, str], object],
    metric_cols: Sequence[str],
    metric_labels: Mapping[str, str],
) -> object:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    date_axis = ts_hourly["dtime"].to_list()
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            metric_labels[metric_cols[0]],
            metric_labels[metric_cols[1]],
            metric_labels[metric_cols[2]],
            metric_labels[metric_cols[3]],
        ],
    )

    for index, col_name in enumerate(metric_cols):
        row = index // 2 + 1
        col_position = index % 2 + 1
        metric_name = metric_labels[col_name]
        selected = best_models.filter(pl.col("metric") == metric_name)
        if selected.height == 0:
            continue

        selected_model = selected["model"][0]
        fitted = fit_payload[(col_name, selected_model)]

        fig.add_trace(
            go.Scatter(
                x=date_axis,
                y=ts_hourly[col_name].to_list(),
                mode="lines",
                name=f"{metric_name} actual",
                line=dict(width=2),
                showlegend=True,
            ),
            row=row,
            col=col_position,
        )
        fig.add_trace(
            go.Scatter(
                x=date_axis,
                y=fitted.fittedvalues.tolist(),
                mode="lines",
                name=f"{metric_name} fitted ({selected_model})",
                line=dict(width=2, dash="dash"),
                showlegend=True,
            ),
            row=row,
            col=col_position,
        )

    fig.update_layout(
        title="Best SARIMA fit per series",
        width=1300,
        height=760,
    )
    fig.update_yaxes(title_text="GB")
    return fig


def plot_model_diagnostics(
    best_models: pl.DataFrame,
    fit_payload: Mapping[tuple[str, str], object],
    metric_cols: Sequence[str],
    metric_labels: Mapping[str, str],
    lags: int = 48,
) -> plt.Figure:
    row_count = len(metric_cols)
    fig, axes = plt.subplots(row_count, 2, figsize=(14, 3.6 * row_count), squeeze=False)

    for row_index, col_name in enumerate(metric_cols):
        metric_name = metric_labels[col_name]
        selected = best_models.filter(pl.col("metric") == metric_name)
        if selected.height == 0:
            continue

        selected_model = selected["model"][0]
        fitted = fit_payload[(col_name, selected_model)]
        residuals = np.asarray(fitted.resid)
        residuals = residuals[np.isfinite(residuals)]
        local_lags = min(lags, max(1, len(residuals) // 2 - 1))

        plot_acf(residuals, lags=local_lags, ax=axes[row_index, 0], zero=False)
        plot_pacf(
            residuals, lags=local_lags, ax=axes[row_index, 1], zero=False, method="ywm"
        )

        axes[row_index, 0].set_title(f"{metric_name} residuals - ACF")
        axes[row_index, 1].set_title(f"{metric_name} residuals - PACF")

    fig.tight_layout()
    return fig
