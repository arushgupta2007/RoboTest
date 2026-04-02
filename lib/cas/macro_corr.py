from loguru import logger
from pathlib import Path
import pandas as pd
import numpy as np
from ..models.assets import Asset
from ..models.config import Config
from ..utils.utils import calculate_sigmoid_score


def get_macro_corr(asset: Asset, history: pd.DataFrame, config: Config):
    logger.info(f"{asset.ticker}: | CAS Calc | Calculating Macro Correlations...")

    def read_macro_data(macro_asset: Asset):
        ma_ticker = macro_asset.ticker
        ma_path = Path(config.data_dir) / "data" / ma_ticker

        if not ma_path.is_dir():
            raise Exception(f"{ma_ticker}: No data available.")

        return pd.read_csv(
            ma_path / f"{ma_ticker}-history-raw.csv", parse_dates=["date"]
        )

    factors = {
        "interest_rate": config.cas.macro_factors_config.interest_rate,
        "inflation": config.cas.macro_factors_config.inflation,
        "usd_index": config.cas.macro_factors_config.usd_index,
        "oil_price": config.cas.macro_factors_config.oil_price,
    }

    if "daily_returns" not in history.columns:
        history["daily_returns"] = history["value"].pct_change()

    for typ, macro in factors.items():
        logger.info(
            f"{asset.ticker}: | CAS Calc | Calculating {typ} - {macro.ticker} Correlation..."
        )

        macro_df = read_macro_data(macro)
        macro_df["daily_returns_macro"] = macro_df["value"].pct_change()

        window = (
            config.cas.macro_factors_config.macro_rolling_years * config.no_trading_days
        )

        merged_returns = history.merge(macro_df, on="date", how="left")

        rolling_cov = (
            merged_returns["daily_returns"]
            .rolling(window)
            .cov(merged_returns["daily_returns_macro"])
        )
        rolling_var = merged_returns["daily_returns_macro"].rolling(window).var()

        k = config.cas.macro_factors_config.normalize_sigmoid_k
        mid = config.cas.macro_factors_config.normalize_sigmoid_mid
        history[f"macro_{typ}_beta"] = np.where(
            (rolling_var > 0), rolling_cov / rolling_var, 0
        )
        history[f"macro_{typ}_beta"] = (
            history[f"macro_{typ}_beta"].replace([np.inf, -np.inf], 0).fillna(0)
        )

        history[f"macro_{typ}_score"] = calculate_sigmoid_score(
            mid - history[f"macro_{typ}_beta"].abs(), k, 0
        ).clip(0, 100)

        logger.info(
            f"{asset.ticker}: | CAS Calc | Calculated {typ} - {macro.ticker} Correlation!"
        )

    history[f"macro_score"] = (
        history[f"macro_interest_rate_score"]
        * config.cas.macro_factors_config.interest_rate_weight
        + history[f"macro_inflation_score"]
        * config.cas.macro_factors_config.inflation_weight
        + history[f"macro_usd_index_score"]
        * config.cas.macro_factors_config.usd_index_weight
        + history[f"macro_oil_price_score"]
        * config.cas.macro_factors_config.oil_price_weight
    )

    logger.info(f"{asset.ticker}: | CAS Calc | Calculated Macro Correlations!")
