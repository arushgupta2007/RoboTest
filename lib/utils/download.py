from math import log
import shutil
from pathlib import Path
from loguru import logger
import yaml
import yfinance as yf
from fredapi import Fred
import pandas as pd
import pandas_market_calendars as mcal
from yfinance.utils import auto_adjust
from ..models.assets import Asset, DataSrc
from ..models.config import Config
from .assets import classify_asset
from .utils import format_short_timedelta


def download_yfinance_meta_data(asset: Asset, config: Config) -> yf.Ticker:
    ticker = asset.ticker

    dat = yf.Ticker(ticker)
    ticker_info = dat.info

    asset.name = ticker_info.get("shortName", ticker)
    asset.description = ticker_info.get(
        "longBusinessSummary", "No Description Provided"
    )

    if not asset.asset_category:
        classify_asset(asset)

    logger.info(
        f"{ticker}: | Data     | Got Metadata\n\tName: {asset.name}\n\tDescription: {asset.description}\n\tCategory: {asset.asset_category}"
    )

    return dat


def download_yfinance_data(asset: Asset, config: Config) -> pd.DataFrame:
    ticker = asset.ticker
    dat = download_yfinance_meta_data(asset, config)

    history = dat.history(
        start=config.data.download_start,
        end=config.data.download_end,
        interval=format_short_timedelta(config.data.freq),
        auto_adjust=True,
    )

    if history.empty:
        logger.error(f"{ticker}: Empty history")
        raise Exception(f"{ticker} has no data!")

    data_tz = history.index.tz  # type: ignore
    history.index = history.index.tz_localize(None).normalize()  # type: ignore

    df = history.reset_index()
    df.rename(columns={"Date": "date"}, inplace=True)

    df.rename(
        columns={
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        },
        inplace=True,
    )

    df["source"] = "yfinance"
    df["ticker"] = ticker
    df["value"] = df["close"]

    date_full_range = pd.date_range(
        start=config.data.download_start,
        end=config.data.download_end,
        freq="D",
        tz=data_tz,
    ).tz_localize(None)

    df = (
        df.set_index("date")
        .reindex(date_full_range)
        .ffill()
        .bfill()
        .reset_index()
        .rename(columns={"index": "date"})
    )

    exchange = mcal.get_calendar(config.trading_days_exchange)
    valid_days = exchange.valid_days(
        start_date=df["date"].min(), end_date=df["date"].max()
    ).tz_localize(None)

    valid_days_df = valid_days.to_frame(index=False, name="date")
    df = df.merge(valid_days_df, on="date", how="inner")

    return df


def download_fred_meta_data(asset: Asset, fred: Fred):
    series_info = fred.get_series_info(asset.ticker)
    asset.name = series_info.get("title", asset.ticker)
    asset.description = series_info.get("notes", "No Descrption Provided")
    logger.info(
        f"{asset.ticker}: | Data     | Got Metadata\n\tName: {asset.name}\n\tDescription: {asset.description}\n\tCategory: {asset.asset_category}"
    )


def download_fred_data(asset: Asset, config: Config, fred: Fred) -> pd.DataFrame:
    download_fred_meta_data(asset, fred)

    series = fred.get_series(
        asset.ticker, config.data.download_start, config.data.download_end
    )

    df = series.reset_index()
    df.columns = ["date", "value"]
    df["source"] = "fred"
    df["ticker"] = asset.ticker

    date_full_range = pd.date_range(
        start=config.data.download_start,
        end=config.data.download_end,
        freq="D",
    )

    df = (
        df.set_index("date")
        .reindex(date_full_range)
        .ffill()
        .bfill()
        .reset_index()
        .rename(columns={"index": "date"})
    )

    exchange = mcal.get_calendar(config.trading_days_exchange)
    valid_days = exchange.valid_days(
        start_date=df["date"].min(), end_date=df["date"].max()
    ).tz_localize(None)

    valid_days_df = valid_days.to_frame(index=False, name="date")
    df = df.merge(valid_days_df, on="date", how="inner")

    return df


def download_asset_data(asset: Asset, config: Config, fred: Fred, force=False):
    ticker = asset.ticker
    logger.info(f"{ticker}: | Data     | Downloading data...")

    asset_hash = asset.asset_hash or "tmp"

    ticker_dir = Path(config.data_dir) / "data" / ticker
    ticker_history_file = ticker_dir / f"{ticker}-history-raw.csv"

    ticker_config_dir = ticker_dir / f"metadata-{asset_hash}"
    ticker_metadata_file = ticker_config_dir / f"{ticker}-metadata.yaml"

    if ticker_history_file.is_file() and not force:
        logger.info(f"{ticker}: Data already exists, skipping download")
        if ticker_metadata_file.is_file():
            with open(ticker_metadata_file, "r") as f:
                yaml_data = yaml.unsafe_load(f)
                loaded_asset = Asset(**yaml_data)

                asset.ticker = loaded_asset.ticker
                asset.name = loaded_asset.name
                asset.description = loaded_asset.description
                asset.asset_category = loaded_asset.asset_category
                asset.data_src = loaded_asset.data_src
                asset.morningstar_rating = loaded_asset.morningstar_rating
                asset.benchmark_asset = loaded_asset.benchmark_asset
                asset.asset_hash = loaded_asset.asset_hash
        else:
            ticker_config_dir.mkdir(exist_ok=True, parents=True)
            match asset.data_src:
                case DataSrc.YFINANCE:
                    download_yfinance_meta_data(asset, config)
                case DataSrc.FRED:
                    download_fred_meta_data(asset, fred)

            asset_metadata_yaml = yaml.dump(asset.model_dump())
            with open(ticker_metadata_file, "w") as f:
                f.write(asset_metadata_yaml)
        return

    if force and ticker_dir.is_dir():
        shutil.rmtree(ticker_dir)

    ticker_config_dir.mkdir(exist_ok=True, parents=True)

    match asset.data_src:
        case DataSrc.YFINANCE:
            df = download_yfinance_data(asset, config)
        case DataSrc.FRED:
            df = download_fred_data(asset, config, fred)

    asset_metadata_yaml = yaml.dump(asset.model_dump())
    with open(ticker_metadata_file, "w") as f:
        f.write(asset_metadata_yaml)

    if len(df) < 5:
        logger.error(f"{ticker}: | Data     | Download Failed! Empty DF!")
        logger.error(df)
        raise Exception("Download Failed! Empty DF!")
    df.to_csv(ticker_history_file)

    logger.info(f"{ticker}: | Data     | Download complete!")
