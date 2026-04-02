import os
from pathlib import Path
from loguru import logger
from fredapi import Fred
import yfinance as yf


def does_ticker_exists_in_fred(ticker: str, fred_api_key: str | None = None) -> bool:
    if fred_api_key is None:
        fred_api_key = os.getenv("FRED_API_KEY")

    fred = Fred(api_key=fred_api_key)
    try:
        fred.get_series_info(ticker)
        return True
    except Exception:
        return False


def does_ticker_exists_in_yfinance(ticker: str) -> bool:
    ticker_data = yf.Ticker(ticker)
    try:
        info = ticker_data.info
        return len(info) > 1
    except Exception as e:
        return False
