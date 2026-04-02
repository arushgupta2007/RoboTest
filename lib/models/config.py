import os
from datetime import date, timedelta
from typing import Dict, List, Tuple
from pydantic import BaseModel, Field, model_validator
from .assets import AssetCategories, Asset
from .risk_profiles import RiskProfiles
from ..utils.utils import format_short_timedelta


class DataDownloadConfig(BaseModel):
    """Configuration for downloading data"""

    download_start: date = date(2006, 1, 1)
    download_end: date = date(2025, 12, 31)
    freq: timedelta = timedelta(days=1)

    max_missing_pct: float = Field(0.05, ge=0, le=0.1)

    @model_validator(mode="after")
    def validate_weights_sum(self):
        allowed_by_yfinance = [
            "1m",
            "2m",
            "5m",
            "15m",
            "30m",
            "60m",
            "90m",
            "1h",
            "4h",
            "1d",
            "5d",
            "1wk",
            "1mo",
            "3mo",
        ]
        if format_short_timedelta(self.freq) not in allowed_by_yfinance:
            raise ValueError(
                f"Invalid freq, expected on of {allowed_by_yfinance}, found {format_short_timedelta(self.freq)}"
            )
        return self


class SharpeConfig(BaseModel):
    """Configuration for the Sharpe Ratio used in the CAS calculation"""

    risk_free_interest: Asset
    sharpe_rolling_years: int = Field(3, ge=1, le=5)

    normalize_sigmoid_k: float = Field(2.5, ge=0, le=5)
    normalize_sigmoid_mid: float = Field(2, ge=0, le=5)


class MacroFactorsConfig(BaseModel):
    """Configuration for the Macro Factors used in the CAS calculation"""

    interest_rate: Asset
    inflation: Asset
    usd_index: Asset
    oil_price: Asset

    interest_rate_weight: float = Field(0.25, ge=0, le=1)
    inflation_weight: float = Field(0.25, ge=0, le=1)
    usd_index_weight: float = Field(0.25, ge=0, le=1)
    oil_price_weight: float = Field(0.25, ge=0, le=1)

    macro_rolling_years: int = Field(3, ge=1, le=5)

    normalize_sigmoid_k: float = Field(5, ge=0, le=10)
    normalize_sigmoid_mid: float = Field(1, ge=0, le=5)

    @model_validator(mode="after")
    def validate_weights_sum(self):
        total = (
            self.interest_rate_weight
            + self.inflation_weight
            + self.usd_index_weight
            + self.oil_price_weight
        )
        if abs(total - 1.0) > 0.001:
            raise ValueError(f"Macro weights must sum to 1.0, got {total}")
        return self


class AlphaGenerationConfig(BaseModel):
    alpha_rolling_years_1: int = Field(3, ge=1, le=7)
    alpha_rolling_years_2: int = Field(5, ge=1, le=7)

    alpha_normalize_k: float = Field(40, ge=1, le=100)
    alpha_score_window_ratio: float = Field(0.5, ge=0, le=1)

    @model_validator(mode="after")
    def validate_rolling_years(self):
        if self.alpha_rolling_years_1 >= self.alpha_rolling_years_2:
            raise ValueError(
                f"Alpha Gen Rolling 1, {self.alpha_rolling_years_1} should be less than Rolling 2 {self.alpha_rolling_years_2}"
            )
        return self


class CASConfig(BaseModel):
    """Configuration for the CAS Calculation"""

    fund_manager_rating_weight: float = Field(0.40, ge=0, le=1)
    alpha_generation_weight: float = Field(0.00, ge=0, le=1)
    sharpe_ratio_weight: float = Field(0.30, ge=0, le=1)
    macro_correlation_weight: float = Field(0.30, ge=0, le=1)
    projection_weight: float = Field(0.00, ge=0, le=1)

    macro_factors_config: MacroFactorsConfig
    sharpe_ratio_config: SharpeConfig
    alpha_generation_config: AlphaGenerationConfig

    cas_config_hash: str | None = None

    @model_validator(mode="after")
    def validate_weights_sum(self):
        total = (
            self.fund_manager_rating_weight
            + self.alpha_generation_weight
            + self.sharpe_ratio_weight
            + self.macro_correlation_weight
            + self.projection_weight
        )
        if abs(total - 1.0) > 0.001:
            raise ValueError(f"CAS weights must sum to 1.0, got {total}")
        return self


class BacktestConfig(BaseModel):
    """Configuration for Backtesting"""

    initial_capital: float = Field(1e6, ge=1e3, le=1e9)

    rebalancing_months: List[int] = [1, 4, 7, 10]
    max_assets_per_category: int = Field(10, ge=1, le=100)

    risk_to_asset_category_dist: Dict[
        RiskProfiles, List[Tuple[float, List[AssetCategories]]]
    ] = {
        RiskProfiles.very_low: [
            (0.8, [AssetCategories.SHORT_TERM_BONDS, AssetCategories.GOVT_SECURITY]),
            (0.2, [AssetCategories.REIT, AssetCategories.LOW_VOL_EQUITY]),
        ],
        RiskProfiles.low: [
            (
                0.5,
                [
                    AssetCategories.MID_TERM_BOND,
                    AssetCategories.LONG_TERM_BOND,
                    AssetCategories.INVIT,
                ],
            ),
            (0.5, [AssetCategories.LARGE_CAP_EQUITY]),
        ],
        RiskProfiles.neutral: [
            (0.6, [AssetCategories.LARGE_CAP_EQUITY, AssetCategories.MID_CAP_EQUITY]),
            (
                0.4,
                [AssetCategories.MID_TERM_BOND, AssetCategories.INTERNATIONAL_EQUITY],
            ),
        ],
        RiskProfiles.high: [
            (0.7, [AssetCategories.MID_CAP_EQUITY, AssetCategories.SMALL_CAP_EQUITY]),
            (0.15, [AssetCategories.INTERNATIONAL_EQUITY]),
            (0.15, [AssetCategories.COMMODITIES]),
        ],
        RiskProfiles.very_high: [
            (
                0.8,
                [
                    AssetCategories.SMALL_CAP_EQUITY,
                    AssetCategories.INTERNATIONAL_EQUITY,
                ],
            ),
            (0.2, [AssetCategories.HIGH_YEILD_BOND]),
        ],
    }

    risk_benchmarks: Dict[RiskProfiles, List[Asset]]

    benchmark_dates: List[Tuple[date, date]]

    backtest_hash: str | None = None

    @model_validator(mode="after")
    def validate_rebalancing(self):
        for i in range(1, len(self.rebalancing_months)):
            if self.rebalancing_months[i] <= self.rebalancing_months[i - 1]:
                raise ValueError("Rebalancing months are not sorted")

        if min(self.rebalancing_months) <= 0 or max(self.rebalancing_months) > 12:
            raise ValueError("Rebalacing months have invalid months")

        return self

    @model_validator(mode="after")
    def validate_risk_asset_dist(self):
        for risk_profile in RiskProfiles:
            if risk_profile not in self.risk_to_asset_category_dist:
                raise ValueError(
                    f"{risk_profile.value} risk profile not in Risk Asset Distribution"
                )

            total = sum(
                weight for weight, _ in self.risk_to_asset_category_dist[risk_profile]
            )
            if abs(total - 1.0) > 0.001:
                raise ValueError(
                    f"{risk_profile.value} risk profile distribution does not sum to 1"
                )

        return self

    @model_validator(mode="after")
    def validate_risk_benchmarks(self):
        for risk_profile in RiskProfiles:
            if risk_profile not in self.risk_benchmarks:
                raise ValueError(
                    f"{risk_profile.value} risk profile not in Risk Benchmarks"
                )
        return self

    @model_validator(mode="after")
    def validate_benchmark_dates(self):
        for st_date, end_date in self.benchmark_dates:
            if end_date <= st_date + timedelta(days=28 * 3):
                raise ValueError(
                    f"Benchmark end date should be atleast 3 months after the start date. St: {st_date}, En: {end_date}"
                )
        return self


class Config(BaseModel):
    data_dir: str

    data: DataDownloadConfig
    cas: CASConfig
    backtest: BacktestConfig

    asset_universe: List[Asset]

    trading_days_exchange: str = "BSE"
    no_trading_days: int = Field(245, ge=240, le=260)

    config_hash: str | None = None

    @model_validator(mode="after")
    def validate_data_dir(self):
        if not os.path.isdir(self.data_dir):
            raise ValueError(f"{self.data_dir}, Data dir is not valid")
        return self

    @model_validator(mode="after")
    def validate_asset_universe_benchmarks(self):
        # Build set of all tickers in asset_universe
        universe_tickers = {asset.ticker for asset in self.asset_universe}
        # Check each asset's benchmark_asset (if specified) is in the universe
        for asset in self.asset_universe:
            if asset.benchmark_asset and asset.benchmark_asset not in universe_tickers:
                raise ValueError(
                    f"Asset '{asset.ticker}' has benchmark_asset '{asset.benchmark_asset}' which is not present in asset_universe"
                )

        return self

    @model_validator(mode="after")
    def validate_benchmark_dates(self):
        for st, end in self.backtest.benchmark_dates:
            if not (self.data.download_start <= st <= self.data.download_end) or not (
                self.data.download_start <= end <= self.data.download_end
            ):
                raise ValueError(
                    f"Benchmark dates should lie within Data Download Period"
                )
        return self
