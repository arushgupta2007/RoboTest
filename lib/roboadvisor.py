from typing import List, Dict, Tuple
from collections import defaultdict
import os
from pathlib import Path
import argparse
from loguru import logger
from fredapi import Fred
from dotenv import load_dotenv
from datetime import date, timedelta
import pandas as pd


from .backtest import execute_backtest
from .models.backtest import StaticMetrics
from .models.assets import AssetsByCategory, CasHistoryByTicker
from .models.risk_profiles import RiskProfiles
from .models.config import Config
from .utils.config import get_cas_hash, get_config_hash, load_config_file
from .utils.download import download_asset_data
from .utils.backtest import (
    get_backtest_hash,
    get_prev_rebalancing,
    get_next_rebalancing,
)
from .utils.assets import get_asset_hash
from .cas import calculate_cas

load_dotenv()


class RoboAdvisor:
    _fred: Fred
    _assets_by_category: AssetsByCategory = defaultdict(list)
    _history_by_ticker: CasHistoryByTicker = defaultdict(pd.DataFrame)
    _backtest_results: List[
        Dict[
            RiskProfiles,
            Tuple[
                pd.DataFrame,
                Dict[date, List[Tuple[float, str]]],
                StaticMetrics,
                pd.DataFrame | None,
                StaticMetrics | None,
            ],
        ]
    ]

    config: Config

    def __init__(
        self,
        config: Config | None = None,
        config_file_path: Path | None = None,
        fred_api_key: str | None = None,
    ):
        if not config:
            config = load_config_file(file_path=config_file_path)

        self.config = config
        self._calculate_hashes()

        if not fred_api_key:
            fred_api_key = os.getenv("FRED_API_KEY", "")
        self.fred = Fred(fred_api_key)

    # TODO: Need to paralalize this
    def download_data(self, force: bool = False):
        for asset in self.config.asset_universe:
            download_asset_data(asset, self.config, self.fred, force=force)

        download_asset_data(
            self.config.cas.macro_factors_config.interest_rate,
            self.config,
            self.fred,
            force=force,
        )
        download_asset_data(
            self.config.cas.macro_factors_config.inflation,
            self.config,
            self.fred,
            force=force,
        )
        download_asset_data(
            self.config.cas.macro_factors_config.usd_index,
            self.config,
            self.fred,
            force=force,
        )
        download_asset_data(
            self.config.cas.macro_factors_config.oil_price,
            self.config,
            self.fred,
            force=force,
        )
        download_asset_data(
            self.config.cas.sharpe_ratio_config.risk_free_interest,
            self.config,
            self.fred,
            force=force,
        )

        for _, benchmarks in self.config.backtest.risk_benchmarks.items():
            for asset in benchmarks:
                download_asset_data(asset, self.config, self.fred, force=force)

        self._assets_by_category = defaultdict(list)
        for asset in self.config.asset_universe:
            self._assets_by_category[asset.asset_category].append(asset)

    # TODO: Need to paralalize this
    def calculate_cas(self, force: bool = False):
        if self._history_by_ticker is None:
            self._assets_by_category = defaultdict(list)

        for asset in self.config.asset_universe:
            self._history_by_ticker[asset.ticker] = calculate_cas(
                asset, self.config, force=force
            )

    # TODO: Need to paralalize this
    def backtest(self, force: bool = False):
        self._backtest_results = []
        for start_date, end_date in self.config.backtest.benchmark_dates:
            curr_result = defaultdict(None)

            start_date = get_prev_rebalancing(start_date, self.config)
            end_date = get_next_rebalancing(end_date + timedelta(days=1), self.config)

            start_date = pd.to_datetime(start_date).tz_localize(None).normalize()
            end_date = pd.to_datetime(end_date).tz_localize(None).normalize()

            filtered_history_by_ticker = {
                ticker: df.loc[(start_date <= df["date"]) & (df["date"] < end_date)]
                for ticker, df in self._history_by_ticker.items()
            }

            for risk_profile in RiskProfiles:
                results = execute_backtest(
                    risk_profile,
                    self.config,
                    start_date,
                    end_date,
                    self._assets_by_category,
                    filtered_history_by_ticker,
                    force=force,
                )
                curr_result[risk_profile] = results

            self._backtest_results.append(curr_result)

    def _calculate_hashes(self):
        if not self.config.config_hash:
            self.config.config_hash = get_config_hash(self.config)
        if not self.config.cas.cas_config_hash:
            self.config.cas.cas_config_hash = get_cas_hash(self.config.cas)
        if not self.config.backtest.backtest_hash:
            self.config.backtest.backtest_hash = get_backtest_hash(self.config.backtest)
        for asset in self.config.asset_universe:
            if not asset.asset_hash:
                asset.asset_hash = get_asset_hash(asset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Roboadvisor V5")
    parser.add_argument("--config", help="Path to config file", type=Path)
    parser.add_argument(
        "--force-download",
        help="Force Redownload of Data",
        action="store_true",
    )
    parser.add_argument(
        "--force-recalc",
        help="Force Re Calculation of CAS scores",
        action="store_true",
    )
    parser.add_argument(
        "--force-backtest",
        help="Force Re execution of Backtest",
        action="store_true",
    )
    parser.add_argument(
        "--pipeline-to",
        help="Till which step should we run the pipline",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    ra = RoboAdvisor(config_file_path=args.config)

    if args.pipeline_to > 0:
        logger.info(f"Dowloading data...")
        ra.download_data(force=args.force_download)
        logger.info(f"Dowload Complete!")
    if args.pipeline_to > 1:
        logger.info(f"Computing CAS scores...")
        ra.calculate_cas(force=args.force_recalc)
        logger.info(f"Computed CAS scores!")
    if args.pipeline_to > 2:
        logger.info(f"Backtesting...")
        ra.backtest(force=args.force_backtest)
        logger.info(f"Backtesting Complete!")

    logger.info(
        f"Completed Pipline! Results saved to {ra.config.data_dir} with hash {ra.config.config_hash}"
    )
