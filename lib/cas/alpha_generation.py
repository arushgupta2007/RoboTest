from pathlib import Path
from loguru import logger
import numpy as np
import pandas as pd
from ..models.assets import Asset
from ..models.config import Config
from ..utils.utils import calculate_sigmoid_score


def get_alpha_generation(asset: Asset, history: pd.DataFrame, config: Config):
    def get_rolling_alpha(log_rets, window):
        rolling_sum = log_rets.rolling(window=window).sum()
        total_return = np.exp(rolling_sum) - 1
        return total_return["asset"] - total_return["benchmark"]

    logger.info(f"{asset.ticker}: | CAS Calc | Calculating Alpha Gen...")

    benchmark_ticker = asset.benchmark_asset

    if not benchmark_ticker:
        logger.warning(f"{asset.ticker}: | CAS Calc | No Benchmark for Asset.")
        history["alpha_gen_score"] = 50
        return

    benchmark_path = Path(config.data_dir) / "data" / benchmark_ticker

    if not benchmark_path.is_dir():
        logger.error(
            f"{asset.ticker}: | CAS Calc | No Benchmark ({benchmark_ticker}) Data found."
        )
        raise Exception(f"{benchmark_ticker}: No data available.")

    if "daily_returns" not in history.columns:
        history["daily_returns"] = history["value"].pct_change()

    benchmark_data = pd.read_csv(
        benchmark_path / f"{benchmark_ticker}-history-raw.csv", parse_dates=["date"]
    )
    benchmark_data["daily_returns"] = benchmark_data["value"].pct_change()

    returns = pd.concat(
        [history["daily_returns"], benchmark_data["daily_returns"]],
        axis=1,
        keys=["asset", "benchmark"],
    )
    log_returns = np.log(1 + returns)

    window_1 = (
        config.cas.alpha_generation_config.alpha_rolling_years_1
        * config.no_trading_days
    )
    window_2 = (
        config.cas.alpha_generation_config.alpha_rolling_years_2
        * config.no_trading_days
    )

    history[f"alpha_{window_1}d"] = get_rolling_alpha(log_returns, window_1)
    history[f"alpha_{window_2}d"] = get_rolling_alpha(log_returns, window_2)

    k = config.cas.alpha_generation_config.alpha_normalize_k
    history[f"alpha_{window_1}d_score"] = calculate_sigmoid_score(
        history[f"alpha_{window_1}d"], k, 0
    )
    history[f"alpha_{window_2}d_score"] = calculate_sigmoid_score(
        history[f"alpha_{window_2}d"], k, 0
    )

    ratio = config.cas.alpha_generation_config.alpha_score_window_ratio
    history[f"alpha_gen_score"] = history[f"alpha_{window_1}d_score"] * ratio + history[
        f"alpha_{window_2}d_score"
    ] * (1 - ratio)
    logger.info(f"{asset.ticker}: | CAS Calc | Calculated Alpha Gen!")
