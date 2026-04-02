from pathlib import Path
from loguru import logger
import pandas as pd

from ..cas.alpha_generation import get_alpha_generation
from ..cas.fund_manager_rating import get_fund_manager_rating
from ..cas.macro_corr import get_macro_corr
from ..cas.sharpe_ratio import get_sharpe_ratio
from ..cas.year_proj import get_proj
from ..models.assets import Asset
from ..models.config import Config


def calculate_cas(asset: Asset, config: Config, force=False) -> pd.DataFrame:
    logger.info(f"{asset.ticker}: | CAS Calc | Calculating CAS Scores...")

    cas_hash = config.cas.cas_config_hash or "tmp"

    asset_ticker = asset.ticker
    asset_path = Path(config.data_dir) / "data" / asset_ticker
    asset_data_file = asset_path / f"{asset_ticker}-history-raw.csv"

    if not asset_path.is_dir():
        logger.error(
            f"{asset.ticker}: | CAS Calc | No Asset ({asset_ticker}) Data found."
        )
        raise Exception(f"{asset_ticker}: No data available.")

    asset_config_dir = asset_path / cas_hash
    asset_config_dir.mkdir(exist_ok=True, parents=True)

    asset_cas_file = asset_config_dir / f"{asset_ticker}-cas.csv"
    if asset_cas_file.is_file() and not force:
        logger.info(f"{asset.ticker}: | CAS Calc | CAS already calculated, skipping.")
        return pd.read_csv(asset_cas_file, parse_dates=["date"])

    asset_cas_file.unlink(missing_ok=True)

    asset_data = pd.read_csv(asset_data_file, parse_dates=["date"])

    logger.info(f"{asset.ticker}: | CAS Calc | DF After Calc:")
    logger.info(asset_data)

    get_fund_manager_rating(asset, asset_data, config)
    get_alpha_generation(asset, asset_data, config)
    get_sharpe_ratio(asset, asset_data, config)
    get_macro_corr(asset, asset_data, config)
    get_proj(asset, asset_data, config)

    asset_data["CAS"] = (
        config.cas.fund_manager_rating_weight * asset_data["fundmanager_score"]
        + config.cas.alpha_generation_weight * asset_data["alpha_gen_score"]
        + config.cas.sharpe_ratio_weight * asset_data["sharpe_score"]
        + config.cas.macro_correlation_weight * asset_data["macro_score"]
        + config.cas.projection_weight * asset_data["proj_score"]
    )

    logger.info(f"{asset.ticker}: | CAS Calc | DF After Calc:")
    logger.info(asset_data[["date", "value", "CAS"]])

    mn, mx = asset_data["CAS"].min(), asset_data["CAS"].max()
    if mn >= 99:
        logger.error(f"{asset.ticker}: | CAS Calc | SUSSSSSS, mn = {mn}, mx = {mx}")

    asset_data.to_csv(asset_cas_file, index=False)

    logger.info(f"{asset.ticker}: | CAS Calc | Calculated CAS Scores!")

    return asset_data
