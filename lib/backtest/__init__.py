from typing import Dict, List, Tuple
from itertools import pairwise
import shutil
from collections import defaultdict
import math
from loguru import logger
import json
from datetime import date, timedelta
from pathlib import Path
import pandas as pd
import pandas_market_calendars as mcal

from lib.models.backtest import StaticMetrics

from ..models.assets import AssetsByCategory, CasHistoryByTicker
from ..models.config import Config
from ..models.risk_profiles import RiskProfiles
from ..utils.backtest import (
    get_next_rebalancing,
    get_prev_rebalancing,
)
from .execution import run_backtest
from .metrics import calculate_metrics


def execute_backtest(
    risk_profile: RiskProfiles,
    config: Config,
    start_date: date,
    end_date: date,
    assets_by_category: AssetsByCategory,
    history_by_ticker: CasHistoryByTicker,
    force=False,
) -> Tuple[
    pd.DataFrame,
    Dict[date, List[Tuple[float, str]]],
    StaticMetrics,
    pd.DataFrame | None,
    StaticMetrics | None,
]:
    start_date = get_prev_rebalancing(start_date, config)
    end_date = get_next_rebalancing(end_date, config)

    logger.info(
        f"{risk_profile}: | Benchmark | Starting benchmark from {start_date} - {end_date}..."
    )

    bt_hash = config.backtest.backtest_hash or "tmp"
    benchmark_id = f"{bt_hash}-{start_date}-{end_date}"
    benchmark_dir = Path(config.data_dir) / "benchmarks" / benchmark_id / risk_profile

    portfolio_file = benchmark_dir / "portfolio.csv"
    portfolio_holdings_file = benchmark_dir / "holdings.json"
    portfoilio_metrics_file = benchmark_dir / "metrics.json"

    comparision_asset = config.backtest.risk_benchmarks[risk_profile][0]
    comparision_asset_file = (
        Path(config.data_dir)
        / "data"
        / comparision_asset.ticker
        / f"{comparision_asset.ticker}-history-raw.csv"
    )
    comparasion_benchmark_file = benchmark_dir / "comparison.csv"
    comparasion_benchmark_metrics_file = benchmark_dir / "comparison-metrics.json"

    if benchmark_dir.is_dir() and not force:

        def convert_null_to_nan(obj):
            for key, value in obj.items():
                if value is None:
                    obj[key] = math.nan
            return obj

        logger.info(
            f"{risk_profile}: | Benchmark | Already have benchmark data. Skipping."
        )
        portfolio_df = pd.read_csv(portfolio_file, parse_dates=["date"])
        with open(portfolio_holdings_file, "r") as f:
            portfolio_at = json.load(f)
            portfolio_at = {date.fromisoformat(k): v for k, v in portfolio_at.items()}
        with open(portfoilio_metrics_file, "r") as f:
            metrics_json = json.load(f)
            metrics_json = convert_null_to_nan(metrics_json)
            static_metrics = StaticMetrics(**metrics_json)
        comparision_asset_df = pd.read_csv(
            comparasion_benchmark_file, parse_dates=["date"]
        )
        with open(comparasion_benchmark_metrics_file, "r") as f:
            cmp_metrics_json = json.load(f)
            cmp_metrics_json = convert_null_to_nan(cmp_metrics_json)
            comparision_metrics = StaticMetrics(**cmp_metrics_json)

        return (
            portfolio_df,
            portfolio_at,
            static_metrics,
            comparision_asset_df,
            comparision_metrics,
        )

    if benchmark_dir.is_dir() and force:
        shutil.rmtree(benchmark_dir)

    benchmark_dir.mkdir(parents=True, exist_ok=True)

    portfolio_df, portfolio_at = run_backtest(
        risk_profile,
        start_date,
        end_date,
        config,
        assets_by_category,
        history_by_ticker,
    )

    portfolio_df, static_metrics = calculate_metrics(portfolio_df, config)

    portfolio_df.to_csv(portfolio_file)
    with open(portfolio_holdings_file, "w") as f:
        serializable_p_at = {k.isoformat(): v for k, v in portfolio_at.items()}
        json.dump(serializable_p_at, f)

    with open(portfoilio_metrics_file, "w") as f:
        f.write(static_metrics.model_dump_json())

    # TODO: Implement list

    if comparision_asset_file.is_file():
        comparision_asset_df = pd.read_csv(comparision_asset_file, parse_dates=["date"])
        comparision_asset_df = comparision_asset_df[
            (comparision_asset_df["date"] >= start_date)
            & (comparision_asset_df["date"] < end_date)
        ]

        comparision_asset_df["value"] = (
            config.backtest.initial_capital
            * comparision_asset_df["value"]
            / comparision_asset_df["value"].iloc[0]
        )

        comparision_asset_df, comparision_metrics = calculate_metrics(
            comparision_asset_df, config, value_column="value"
        )

        comparision_asset_df.to_csv(comparasion_benchmark_file)

        with open(comparasion_benchmark_metrics_file, "w") as f:
            f.write(comparision_metrics.model_dump_json())

    else:
        comparision_asset_df, comparision_metrics = None, None
        logger.warning(
            f"{risk_profile}: | Benchmark | No Comparasion Benchmark Data. Skipping."
        )

    logger.info(
        f"{risk_profile}: | Benchmark | Finished benchmark {start_date} - {end_date}!"
    )
    return (
        portfolio_df,
        portfolio_at,
        static_metrics,
        comparision_asset_df,
        comparision_metrics,
    )
