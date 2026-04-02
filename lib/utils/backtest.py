from typing import List
from datetime import date, timedelta
import hashlib
import pandas as pd
import pandas_market_calendars as mcal
from ..models.config import BacktestConfig, Config


def get_prev_rebalancing(target_date: date, config: Config) -> date:
    exchange = mcal.get_calendar(config.trading_days_exchange)
    valid_days = exchange.valid_days(
        target_date - timedelta(days=365), target_date
    ).tz_localize(None)

    # Issue with pyright not knowing DatetimeIndex functions
    month_mask = valid_days.month.isin(config.backtest.rebalancing_months)  # type: ignore
    month_filtered = valid_days[month_mask]

    month_filtered_s = month_filtered.to_series()
    rb_dates = month_filtered_s.groupby(
        [month_filtered_s.dt.year, month_filtered_s.dt.month]
    ).min()

    normalize_dt = (
        pd.to_datetime(rb_dates.iloc[-1].date()).tz_localize(None).normalize()  # type: ignore
    )

    return normalize_dt


def get_next_rebalancing(target_date: date, config: Config) -> date:
    exchange = mcal.get_calendar(config.trading_days_exchange)
    valid_days = exchange.valid_days(
        target_date, target_date + timedelta(days=365)
    ).tz_localize(None)

    # Issue with pyright not knowing DatetimeIndex functions
    month_mask = valid_days.month.isin(config.backtest.rebalancing_months)  # type: ignore
    month_filtered = valid_days[month_mask]

    month_filtered_s = month_filtered.to_series()
    rb_dates = month_filtered_s.groupby(
        [month_filtered_s.dt.year, month_filtered_s.dt.month]
    ).min()

    normalize_dt = (
        pd.to_datetime(rb_dates.iloc[0].date()).tz_localize(None).normalize()  # type: ignore
    )

    return normalize_dt


def get_rebalancing_dates_between(
    start_date: date, end_date: date, config: Config
) -> pd.DatetimeIndex:
    exchange = mcal.get_calendar(config.trading_days_exchange)
    valid_days = exchange.valid_days(start_date, end_date).tz_localize(None)

    # Issue with pyright not knowing DatetimeIndex functions
    month_mask = valid_days.month.isin(config.backtest.rebalancing_months)  # type: ignore
    month_filtered = valid_days[month_mask]

    month_filtered_s = month_filtered.to_series()
    rb_dates = month_filtered_s.groupby(
        [month_filtered_s.dt.year, month_filtered_s.dt.month]
    ).min()

    return pd.DatetimeIndex(rb_dates).tz_localize(None)


def get_backtest_hash(model: BacktestConfig) -> str:
    config_json = model.model_dump_json(serialize_as_any=True)
    hash_obj = hashlib.sha256(config_json.encode("utf-8"))
    return hash_obj.hexdigest()[:20]
