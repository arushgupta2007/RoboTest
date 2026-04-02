from typing import Tuple
import pandas as pd
import numpy as np
from scipy import stats

from ..models.config import Config
from ..models.backtest import StaticMetrics


def calculate_metrics(
    df: pd.DataFrame, config: Config, value_column: str = "portfolio_value"
) -> Tuple[pd.DataFrame, StaticMetrics]:
    df["daily_returns"] = df[value_column].pct_change()

    # Drawdown
    running_max = df[value_column].cummax()
    df["drawdown_underwater"] = (df[value_column] - running_max) / running_max

    # Sharpe
    sharpe_rolling_window = 30
    if len(df) >= sharpe_rolling_window:
        rolling_mean = df["daily_returns"].rolling(window=sharpe_rolling_window).mean()
        rolling_std = df["daily_returns"].rolling(window=sharpe_rolling_window).std()
        df["rolling_sharpe_30d"] = (rolling_mean / rolling_std) * np.sqrt(
            config.no_trading_days
        )
    else:
        df["rolling_sharpe_30d"] = np.nan

    # Volatility
    vol_rolling_window = 30
    df["rolling_vol_30d"] = df["daily_returns"].rolling(
        window=vol_rolling_window
    ).std() * np.sqrt(config.no_trading_days)

    # Calculate Static Metrics
    total_return = (df[value_column].iloc[-1] - df[value_column].iloc[0]) / df[
        value_column
    ].iloc[0]

    # Annualized return
    n_days = len(df)
    annualized_returns = (1 + total_return) ** (config.no_trading_days / n_days) - 1

    # Max drawdown
    max_drawdown = float(df["drawdown_underwater"].min())  # type: ignore

    # Sharpe ratio: mean daily returns / std daily returns * sqrt(252)
    mean_daily_return = float(df["daily_returns"].mean())  # type: ignore
    std_daily_return = float(df["daily_returns"].std())  # type: ignore
    sharpe_ratio = (
        (mean_daily_return / std_daily_return) * np.sqrt(config.no_trading_days)
        if std_daily_return > 0
        else np.nan
    )

    # Skewness and Kurtosis of returns
    returns_clean = df["daily_returns"].dropna()
    if len(returns_clean) > 0:
        skewness = float(stats.skew(returns_clean))  # type: ignore
        kurtosis = float(stats.kurtosis(returns_clean))  # type: ignore
    else:
        skewness = np.nan
        kurtosis = np.nan

    static_metrics = StaticMetrics(
        total_return=float(total_return),
        annualized_returns=float(annualized_returns),
        max_drawdown=float(max_drawdown),
        sharpe_ratio=float(sharpe_ratio),
        skewness=float(skewness),
        kurtosis=float(kurtosis),
    )

    return df, static_metrics
