from enum import Enum
from pydantic import BaseModel, Field, model_validator
from typing import Dict, List
import pandas as pd
from ..utils.data import does_ticker_exists_in_fred, does_ticker_exists_in_yfinance


class DataSrc(Enum):
    YFINANCE = "yfinance"
    FRED = "fred"


class AssetCategories(str, Enum):
    SHORT_TERM_BONDS = "short_term_bond"
    MID_TERM_BOND = "mid_term_bond"
    LONG_TERM_BOND = "long_term_bond"
    HIGH_YEILD_BOND = "high_yield_bond"

    REIT = "reit"

    LOW_VOL_EQUITY = "low_vol_equity"

    GOVT_SECURITY = "government_security"

    INVIT = "invit"

    LARGE_CAP_EQUITY = "large_cap_equity"
    MID_CAP_EQUITY = "mid_cap_equity"
    SMALL_CAP_EQUITY = "small_cap_equity"
    INTERNATIONAL_EQUITY = "international_equity"

    COMMODITIES = "commodity"

    UNINVESTABLE = "uninvestable"


class Asset(BaseModel):
    ticker: str
    name: str | None = None
    description: str | None = None
    asset_category: AssetCategories
    data_src: DataSrc = DataSrc.YFINANCE

    morningstar_rating: float = Field(3.0, ge=1.0, le=5.0)

    benchmark_asset: str | None = None

    asset_hash: str | None = None

    @model_validator(mode="after")
    def validate_ticker_values(self):
        # match self.data_src:
        #     case DataSrc.YFINANCE:
        #         if not does_ticker_exists_in_yfinance(self.ticker):
        #             raise ValueError(
        #                 f"{self.ticker}: Ticker does not exist in YFinance API"
        #             )
        #     case DataSrc.FRED:
        #         if not does_ticker_exists_in_fred(self.ticker):
        #             raise ValueError(
        #                 f"{self.ticker}: Ticker does not exist in FRED API"
        #             )

        # if self.benchmark_asset and not does_ticker_exists_in_yfinance(
        #     self.benchmark_asset
        # ):
        #     raise ValueError(
        #         f"{self.benchmark_asset}: Ticker does not exist in YFinance API"
        #     )

        return self


AssetsByCategory = Dict[AssetCategories, List[Asset]]
CasHistoryByTicker = Dict[str, pd.DataFrame]
