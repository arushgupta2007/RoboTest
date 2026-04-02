from typing import Dict, List, Tuple
from datetime import date
from collections import defaultdict
from itertools import pairwise
from loguru import logger
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from ..models.assets import AssetsByCategory, CasHistoryByTicker
from ..models.config import Config
from ..models.risk_profiles import RiskProfiles
from ..utils.backtest import get_rebalancing_dates_between


def run_backtest(
    risk_profile: RiskProfiles,
    start_date: date,
    end_date: date,
    config: Config,
    assets_by_category: AssetsByCategory,
    history_by_ticker: CasHistoryByTicker,
) -> Tuple[pd.DataFrame, Dict[date, List[Tuple[float, str]]]]:
    rb_dates = get_rebalancing_dates_between(start_date, end_date, config)

    exchange = mcal.get_calendar(config.trading_days_exchange)
    valid_days = exchange.valid_days(start_date, end_date).tz_localize(None).normalize()  # type: ignore

    current_nav = config.backtest.initial_capital

    distribution = config.backtest.risk_to_asset_category_dist[risk_profile]
    complete_dfs = []
    portfolio_at: Dict[date, List[Tuple[float, str]]] = defaultdict(list)
    for fro, to in pairwise(rb_dates):
        current_valid_days = valid_days[(valid_days >= fro) & (valid_days < to)]
        df = current_valid_days.to_frame(index=False, name="date")

        df["norm_portfolio"] = 0

        current_portfolio = []
        for ratio, allowed_asset_categories in distribution:
            assets_considered = set()
            cas_scores: List[Tuple[float, str]] = []
            for category in allowed_asset_categories:
                for asset in assets_by_category[category]:
                    if asset.ticker in assets_considered:
                        continue
                    assets_considered.add(asset.ticker)

                    history = history_by_ticker[asset.ticker]
                    pos = history["date"].values.searchsorted(fro)
                    if pos < len(history):
                        cas_score = history.iloc[pos]["CAS"]
                        if np.isnan(cas_score):
                            cas_score = 50
                        cas_scores.append((cas_score, asset.ticker))
                    else:
                        logger.warning(
                            f"{risk_profile}: | Benchmark | Cannot find CAS for {asset.ticker} on {to}. Skipping."
                        )

            cas_scores.sort(reverse=True)
            filtered_cas = cas_scores[: config.backtest.max_assets_per_category]

            total_cas = sum(x for x, _ in filtered_cas)
            current_portfolio.extend(
                [
                    (float(ratio * ccas / total_cas), asset_ticker)
                    for ccas, asset_ticker in filtered_cas
                ]
            )

            for ccas, asset_ticker in filtered_cas:
                history = history_by_ticker[asset_ticker]
                history = history[(history["date"] >= fro) & (history["date"] < to)]

                if len(history) != len(df):
                    logger.error(
                        f"{risk_profile}: | Benckmark | Filtered history of asset {asset_ticker} ({len(history)} days) does not match valid days ({len(df)} days)"
                    )
                    raise Exception("Invalid data")

                history_norm_value = 100 * history["value"] / history["value"].iloc[0]  # type: ignore
                history_norm_value = history_norm_value.reset_index(drop=True)

                df["norm_portfolio"] += (ratio * ccas / total_cas) * history_norm_value

        portfolio_at[fro.date()] = current_portfolio
        df["portfolio_value"] = df["norm_portfolio"] * current_nav / 100
        current_nav = df["portfolio_value"].iloc[-1]

        complete_dfs.append(df)

    portfolio_df = pd.concat(complete_dfs)
    return portfolio_df, portfolio_at
