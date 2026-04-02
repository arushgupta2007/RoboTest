from loguru import logger
from pathlib import Path
import pandas as pd
import numpy as np
from ..models.assets import Asset
from ..models.config import Config
from ..utils.utils import calculate_sigmoid_score


def get_sharpe_ratio(asset: Asset, history: pd.DataFrame, config: Config):
    logger.info(f"{asset.ticker}: | CAS Calc | Calculating Sharpe...")

    risk_free_ticker = config.cas.sharpe_ratio_config.risk_free_interest.ticker
    risk_free_path = Path(config.data_dir) / "data" / risk_free_ticker

    if not risk_free_path.is_dir():
        logger.error(
            f"{asset.ticker}: | CAS Calc | No Risk Free ({risk_free_ticker}) Data found."
        )
        raise Exception(f"{risk_free_ticker}: No data available.")

    risk_free_data = pd.read_csv(
        risk_free_path / f"{risk_free_ticker}-history-raw.csv", parse_dates=["date"]
    )
    if risk_free_data["value"].max() > 1:
        risk_free_data["value"] /= 100

    if "daily_returns" not in history.columns:
        history["daily_returns"] = history["value"].pct_change()

    # Standard Approx
    risk_free_data["daily_returns_rf"] = (
        risk_free_data["value"] / config.no_trading_days
    )

    merged_returns = history.merge(risk_free_data, on="date", how="left")
    history["sharpe_excess_returns"] = (
        merged_returns["daily_returns"] - merged_returns["daily_returns_rf"]
    )

    window = (
        config.cas.sharpe_ratio_config.sharpe_rolling_years * config.no_trading_days
    )
    rolling = history["sharpe_excess_returns"].rolling(window)
    r_mean = rolling.mean()
    r_std = rolling.std()
    history["sharpe_rolling"] = np.where(
        (r_std > 0) & (r_std.notna()),
        (r_mean / r_std) * np.sqrt(config.no_trading_days),
        0,
    )

    history["sharpe_rolling"] = (
        history["sharpe_rolling"].replace([np.inf, -np.inf], 0).fillna(0)
    )

    history["sharpe_score"] = calculate_sigmoid_score(
        history["sharpe_rolling"],
        config.cas.sharpe_ratio_config.normalize_sigmoid_k,
        config.cas.sharpe_ratio_config.normalize_sigmoid_mid,
    ).clip(0, 100)

    logger.info(f"{asset.ticker}: | CAS Calc | Calculated Sharpe!")
