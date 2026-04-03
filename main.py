from loguru import logger
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
import yaml
from datetime import date, datetime
import sys

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from lib.roboadvisor import RoboAdvisor
from lib.models.config import (
    Config,
    DataDownloadConfig,
    CASConfig,
    BacktestConfig,
    AlphaGenerationConfig,
    SharpeConfig,
    MacroFactorsConfig,
)
from lib.models.risk_profiles import RiskProfiles
from lib.utils.config import load_config_file, get_config_hash
from lib.backtest.metrics import calculate_metrics
from lib.models.assets import AssetCategories, Asset, DataSrc
from lib.questionnaire import calculate_portfolio_weights

# Page config
st.set_page_config(page_title="RoboAdvisor Backtest", layout="wide")

# Initialize session state
if "pipeline_run" not in st.session_state:
    st.session_state.pipeline_run = False
if "backtest_results" not in st.session_state:
    st.session_state.backtest_results = None
if "config" not in st.session_state:
    st.session_state.config = None
if "config_dict" not in st.session_state:
    st.session_state.config_dict = None
if "custom_portfolio_weights" not in st.session_state:
    st.session_state.custom_portfolio_weights = None
if "custom_portfolio_df" not in st.session_state:
    st.session_state.custom_portfolio_df = None


def load_config_from_yaml(yaml_str: str) -> Config:
    """Load Config from YAML string"""
    data = yaml.safe_load(yaml_str)
    config = Config(**data)
    config.config_hash = get_config_hash(config)
    return config


def config_builder_page():
    st.header("Config Builder")
    st.write(
        "Build your configuration interactively. Upload an existing config.yaml to edit, or start from scratch."
    )

    # Load default config for reference
    try:
        with open("lib/default-config.yaml", "r") as f:
            default_config = yaml.safe_load(f)
    except FileNotFoundError:
        default_config = {}

    # File uploader
    uploaded_file = st.file_uploader(
        "Upload config.yaml", type=["yaml", "yml"], key="cb_upload"
    )
    if uploaded_file:
        try:
            loaded_config = yaml.safe_load(uploaded_file)
            st.success("Config loaded successfully!")
        except Exception as e:
            st.error(f"Failed to parse YAML: {e}")
            loaded_config = default_config
    else:
        loaded_config = default_config

    # Initialize session state config dict if not present
    if st.session_state.config_dict is None:
        st.session_state.config_dict = loaded_config

    config = st.session_state.config_dict

    # Helper to get with default
    def get_nested(keys, default=None):
        d = config
        for k in keys:
            if isinstance(d, dict):
                d = d.get(k, default)
            else:
                return default
        return d if d is not None else default

    # Options for dropdowns
    asset_cat_options = [cat.value for cat in AssetCategories]
    data_src_options = [ds.value for ds in DataSrc]

    # =============================
    # Date Range Management (outside form)
    # =============================
    st.subheader("7. Backtest Config (continued)")
    st.write("Benchmark Date Ranges")
    # Initialize date ranges in session state if not present
    if "cb_date_ranges" not in st.session_state:
        st.session_state.cb_date_ranges = []
        # Load from config
        backtest_cfg = get_nested(["backtest"], {})
        for dr in backtest_cfg.get("benchmark_dates", []):
            if isinstance(dr, (list, tuple)) and len(dr) == 2:
                start = pd.to_datetime(dr[0]).date()
                end = pd.to_datetime(dr[1]).date()
                st.session_state.cb_date_ranges.append({"start": start, "end": end})
    # Display existing ranges with remove
    if st.session_state.cb_date_ranges:
        st.write("Current ranges:")
        for i, dr in enumerate(st.session_state.cb_date_ranges):
            col1, col2, col3 = st.columns([3, 3, 1])
            with col1:
                st.write(f"{dr['start']} to {dr['end']}")
            with col3:
                if st.button("Remove", key=f"cb_rem_{i}"):
                    st.session_state.cb_date_ranges.pop(i)
                    st.rerun()
    # Add new range
    with st.expander("Add New Date Range"):
        col1, col2, col3 = st.columns(3)
        with col1:
            new_start = st.date_input("Start", key="cb_new_start")
        with col2:
            new_end = st.date_input("End", key="cb_new_end")
        with col3:
            if st.button("Add", key="cb_add_btn"):
                if new_start and new_end:
                    st.session_state.cb_date_ranges.append(
                        {"start": new_start, "end": new_end}
                    )
                    st.rerun()

    # =============================
    # Main Config Form
    # =============================
    with st.form("config_form"):
        st.subheader("1. Data Directory")
        data_dir = st.text_input(
            "Data Directory",
            value=get_nested(["data_dir"], "./lib/data"),
            disabled=True,
        )

        st.subheader("2. Data Download Settings")
        col1, col2, col3 = st.columns(3)
        with col1:
            download_start_val = get_nested(["data", "download_start"], "2010-01-01")
            if isinstance(download_start_val, date):
                pass
            else:
                download_start_val = pd.to_datetime(download_start_val).date()
            download_start = st.date_input(
                "Download Start", value=download_start_val, key="form_download_start"
            )
        with col2:
            download_end_val = get_nested(["data", "download_end"], "2025-12-31")
            if isinstance(download_end_val, date):
                pass
            else:
                download_end_val = pd.to_datetime(download_end_val).date()
            download_end = st.date_input(
                "Download End", value=download_end_val, key="form_download_end"
            )
        with col3:
            freq_options = [
                "1d",
                "1wk",
                "1mo",
                "3mo",
                "1m",
                "2m",
                "5m",
                "15m",
                "30m",
                "60m",
                "90m",
                "4h",
            ]
            freq_default = get_nested(["data", "freq"], "1d")
            freq_idx = (
                freq_options.index(freq_default) if freq_default in freq_options else 0
            )
            freq = st.selectbox(
                "Frequency", options=freq_options, index=freq_idx, key="form_freq"
            )
        max_missing_pct = st.slider(
            "Max Missing %",
            0.0,
            0.1,
            value=float(get_nested(["data", "max_missing_pct"], 0.05)),
            step=0.01,
            key="form_max_missing",
        )

        st.subheader("3. CAS Weights (must sum to 1.0)")
        col1, col2, col3, col4, col5 = st.columns(5)
        with col1:
            fund_manager_weight = st.slider(
                "Fund Manager",
                0.0,
                1.0,
                value=float(get_nested(["cas", "fund_manager_rating_weight"], 0.4)),
                step=0.05,
                key="slider_fund_manager",
            )
        with col2:
            alpha_weight = st.slider(
                "Alpha Generation",
                0.0,
                1.0,
                value=float(get_nested(["cas", "alpha_generation_weight"], 0.0)),
                step=0.05,
                key="slider_alpha",
            )
        with col3:
            sharpe_weight = st.slider(
                "Sharpe Ratio",
                0.0,
                1.0,
                value=float(get_nested(["cas", "sharpe_ratio_weight"], 0.3)),
                step=0.05,
                key="slider_sharpe",
            )
        with col4:
            macro_weight = st.slider(
                "Macro Correlation",
                0.0,
                1.0,
                value=float(get_nested(["cas", "macro_correlation_weight"], 0.3)),
                step=0.05,
                key="slider_macro",
            )
        with col5:
            projection_weight = st.slider(
                "Projection",
                0.0,
                1.0,
                value=float(get_nested(["cas", "projection_weight"], 0.0)),
                step=0.05,
                key="slider_projection",
            )

        st.subheader("4. Macro Factors Config")
        st.write(
            "Define the 4 macro factors (interest_rate, inflation, usd_index, oil_price)"
        )
        macro_factors = ["interest_rate", "inflation", "usd_index", "oil_price"]
        macro_cfg = {}
        for factor in macro_factors:
            with st.expander(factor):
                factor_cfg = get_nested(["cas", "macro_factors_config", factor], {})
                col1, col2 = st.columns(2)
                with col1:
                    ticker = st.text_input(
                        f"Ticker ({factor})",
                        value=factor_cfg.get(
                            "ticker",
                            (
                                factor.upper()
                                if factor == "interest_rate"
                                else (
                                    "PCEPI"
                                    if factor == "inflation"
                                    else (
                                        "TWEXBGSMTH"
                                        if factor == "usd_index"
                                        else "DCOILWTICO"
                                    )
                                )
                            ),
                        ),
                        key=f"macro_ticker_{factor}",
                    )
                with col2:
                    data_src = st.selectbox(
                        f"Data Source ({factor})",
                        options=data_src_options,
                        index=(
                            data_src_options.index(factor_cfg.get("data_src", "fred"))
                            if factor_cfg.get("data_src", "fred") in data_src_options
                            else 0
                        ),
                        key=f"macro_src_{factor}",
                    )
                # Fixed values for macro factors
                asset_category = "uninvestable"
                morningstar_rating = 3.0
                benchmark_asset = ticker
                macro_cfg[factor] = {
                    "ticker": ticker,
                    "asset_category": asset_category,
                    "data_src": data_src,
                    "morningstar_rating": morningstar_rating,
                    "benchmark_asset": benchmark_asset,
                }
        # Macro weights
        st.write("Macro Factor Weights (must sum to 1.0)")
        col1, col2, col3, col4 = st.columns(4)
        macro_cfg_parent = get_nested(["cas", "macro_factors_config"], {})
        with col1:
            ir_weight = st.slider(
                "Interest Rate Weight",
                0.0,
                1.0,
                value=float(macro_cfg_parent.get("interest_rate_weight", 0.25)),
                step=0.05,
                key="slider_ir_weight",
            )
        with col2:
            infl_weight = st.slider(
                "Inflation Weight",
                0.0,
                1.0,
                value=float(macro_cfg_parent.get("inflation_weight", 0.25)),
                step=0.05,
                key="slider_infl_weight",
            )
        with col3:
            usd_weight = st.slider(
                "USD Index Weight",
                0.0,
                1.0,
                value=float(macro_cfg_parent.get("usd_index_weight", 0.25)),
                step=0.05,
                key="slider_usd_weight",
            )
        with col4:
            oil_weight = st.slider(
                "Oil Price Weight",
                0.0,
                1.0,
                value=float(macro_cfg_parent.get("oil_price_weight", 0.25)),
                step=0.05,
                key="slider_oil_weight",
            )
        macro_rolling_years = st.slider(
            "Macro Rolling Years",
            1,
            5,
            value=int(
                get_nested(["cas", "macro_factors_config", "macro_rolling_years"], 3)
            ),
            key="slider_macro_rolling",
        )
        col1, col2 = st.columns(2)
        with col1:
            normalize_sigmoid_k = st.slider(
                "Normalize Sigmoid K (Macro)",
                0.0,
                10.0,
                value=float(
                    get_nested(
                        ["cas", "macro_factors_config", "normalize_sigmoid_k"], 5.0
                    )
                ),
                step=0.5,
                key="slider_macro_k",
            )
        with col2:
            normalize_sigmoid_mid = st.slider(
                "Normalize Sigmoid Mid (Macro)",
                0.0,
                5.0,
                value=float(
                    get_nested(
                        ["cas", "macro_factors_config", "normalize_sigmoid_mid"], 1.0
                    )
                ),
                step=0.25,
                key="slider_macro_mid",
            )

        st.subheader("5. Sharpe Ratio Config")
        sharpe_cfg = get_nested(["cas", "sharpe_ratio_config"], {})
        rf_asset = sharpe_cfg.get("risk_free_interest", {})
        col1, col2 = st.columns(2)
        with col1:
            rf_ticker = st.text_input(
                "Risk-Free Ticker",
                value=rf_asset.get("ticker", "DGS3MO"),
                key="sharpe_rf_ticker",
            )
        with col2:
            rf_data_src = st.selectbox(
                "Risk-Free Data Source",
                options=data_src_options,
                index=(
                    data_src_options.index(rf_asset.get("data_src", "fred"))
                    if rf_asset.get("data_src", "fred") in data_src_options
                    else 0
                ),
                key="sharpe_rf_src",
            )
        # Fixed values for risk-free asset
        rf_asset_cat = "uninvestable"
        rf_morningstar = 3.0
        rf_benchmark = rf_ticker
        sharpe_rolling_years = st.slider(
            "Sharpe Rolling Years",
            1,
            5,
            value=int(sharpe_cfg.get("sharpe_rolling_years", 3)),
            key="sharpe_rolling",
        )
        col1, col2 = st.columns(2)
        with col1:
            sharpe_sigmoid_k = st.slider(
                "Normalize Sigmoid K (Sharpe)",
                0.0,
                5.0,
                value=float(sharpe_cfg.get("normalize_sigmoid_k", 2.5)),
                step=0.25,
                key="sharpe_sigmoid_k",
            )
        with col2:
            sharpe_sigmoid_mid = st.slider(
                "Normalize Sigmoid Mid (Sharpe)",
                0.0,
                5.0,
                value=float(sharpe_cfg.get("normalize_sigmoid_mid", 2.0)),
                step=0.25,
                key="sharpe_sigmoid_mid",
            )

        st.subheader("6. Alpha Generation Config")
        alpha_cfg = get_nested(["cas", "alpha_generation_config"], {})
        col1, col2 = st.columns(2)
        with col1:
            alpha_rolling_1 = st.slider(
                "Alpha Rolling Years 1",
                1,
                7,
                value=int(alpha_cfg.get("alpha_rolling_years_1", 3)),
                key="alpha_rolling_1",
            )
        with col2:
            alpha_rolling_2 = st.slider(
                "Alpha Rolling Years 2",
                1,
                7,
                value=int(alpha_cfg.get("alpha_rolling_years_2", 5)),
                key="alpha_rolling_2",
            )
        col1, col2 = st.columns(2)
        with col1:
            alpha_normalize_k = st.slider(
                "Alpha Normalize K",
                1.0,
                100.0,
                value=float(alpha_cfg.get("alpha_normalize_k", 40.0)),
                step=1.0,
                key="alpha_norm_k",
            )
        with col2:
            alpha_score_window_ratio = st.slider(
                "Alpha Score Window Ratio",
                0.0,
                1.0,
                value=float(alpha_cfg.get("alpha_score_window_ratio", 0.5)),
                step=0.05,
                key="alpha_window_ratio",
            )

        st.subheader("7. Backtest Config (part 1)")
        backtest_cfg = get_nested(["backtest"], {})
        col1, col2, col3 = st.columns(3)
        with col1:
            initial_capital = st.number_input(
                "Initial Capital",
                min_value=1e3,
                max_value=1e9,
                value=float(backtest_cfg.get("initial_capital", 1e6)),
                step=1e4,
                key="backtest_capital",
            )
        with col2:
            max_assets_per_category = st.number_input(
                "Max Assets per Category",
                min_value=1,
                max_value=100,
                value=int(backtest_cfg.get("max_assets_per_category", 10)),
                step=1,
                key="backtest_max_assets",
            )
        with col3:
            rebalancing_options = list(range(1, 13))
            rebalancing_months = st.multiselect(
                "Rebalancing Months",
                options=rebalancing_options,
                default=sorted(backtest_cfg.get("rebalancing_months", [1, 4, 7, 10])),
                key="backtest_rebalancing",
            )

        st.write(
            "Risk Benchmarks: Enter tickers for each risk profile (comma-separated)"
        )
        risk_benchmarks = {}
        for rp in RiskProfiles:
            rp_key = rp.value
            default_tickers = backtest_cfg.get("risk_benchmarks", {}).get(rp_key, [])
            if (
                isinstance(default_tickers, list)
                and len(default_tickers) > 0
                and isinstance(default_tickers[0], dict)
            ):
                tickers = [d.get("ticker", d) for d in default_tickers]
            else:
                tickers = default_tickers
            tickers_str = st.text_input(
                f"Benchmark Tickers for {rp_key}",
                value=", ".join(tickers),
                key=f"cb_bench_{rp_key}",
            )
            risk_benchmarks[rp_key] = [
                {
                    "ticker": t.strip(),
                    "asset_category": "uninvestable",
                    "data_src": "yfinance",
                    "morningstar_rating": 3,
                    "benchmark_asset": t.strip(),
                }
                for t in tickers_str.split(",")
                if t.strip()
            ]

        st.subheader("8. Asset Universe")
        st.write("Edit the asset list below. You can add, remove, or modify rows.")
        # Prepare asset dataframe from config
        asset_data = []
        for asset in config.get("asset_universe", []):
            asset_data.append(
                {
                    "ticker": asset.get("ticker", ""),
                    "name": asset.get("name", ""),
                    "description": asset.get("description", ""),
                    "asset_category": asset.get("asset_category", ""),
                    "data_src": asset.get("data_src", "yfinance"),
                    "morningstar_rating": asset.get("morningstar_rating", 3.0),
                    "benchmark_asset": asset.get("benchmark_asset", ""),
                }
            )
        # Use data_editor
        edited_assets = st.data_editor(
            asset_data,
            num_rows="dynamic",
            use_container_width=True,
            column_config={
                "ticker": st.column_config.TextColumn("Ticker", required=True),
                "name": st.column_config.TextColumn("Name"),
                "description": st.column_config.TextColumn("Description"),
                "asset_category": st.column_config.SelectboxColumn(
                    "Asset Category", options=asset_cat_options, required=True
                ),
                "data_src": st.column_config.SelectboxColumn(
                    "Data Source", options=data_src_options, required=True
                ),
                "morningstar_rating": st.column_config.NumberColumn(
                    "Morningstar Rating",
                    min_value=1.0,
                    max_value=5.0,
                    step=0.5,
                    required=True,
                ),
                "benchmark_asset": st.column_config.TextColumn("Benchmark Asset"),
            },
        )

        submitted = st.form_submit_button("Generate Config")

    if submitted:
        # Build config dict from form values
        new_config = {
            "data_dir": data_dir,
            "data": {
                "download_start": download_start,
                "download_end": download_end,
                "freq": freq,
                "max_missing_pct": max_missing_pct,
            },
            "cas": {
                "fund_manager_rating_weight": fund_manager_weight,
                "alpha_generation_weight": alpha_weight,
                "sharpe_ratio_weight": sharpe_weight,
                "macro_correlation_weight": macro_weight,
                "projection_weight": projection_weight,
                "macro_factors_config": {
                    "interest_rate": macro_cfg["interest_rate"],
                    "inflation": macro_cfg["inflation"],
                    "usd_index": macro_cfg["usd_index"],
                    "oil_price": macro_cfg["oil_price"],
                    "interest_rate_weight": ir_weight,
                    "inflation_weight": infl_weight,
                    "usd_index_weight": usd_weight,
                    "oil_price_weight": oil_weight,
                    "macro_rolling_years": macro_rolling_years,
                    "normalize_sigmoid_k": normalize_sigmoid_k,
                    "normalize_sigmoid_mid": normalize_sigmoid_mid,
                },
                "sharpe_ratio_config": {
                    "risk_free_interest": {
                        "ticker": rf_ticker,
                        "asset_category": rf_asset_cat,
                        "data_src": rf_data_src,
                        "morningstar_rating": rf_morningstar,
                        "benchmark_asset": rf_benchmark,
                    },
                    "sharpe_rolling_years": sharpe_rolling_years,
                    "normalize_sigmoid_k": sharpe_sigmoid_k,
                    "normalize_sigmoid_mid": sharpe_sigmoid_mid,
                },
                "alpha_generation_config": {
                    "alpha_rolling_years_1": alpha_rolling_1,
                    "alpha_rolling_years_2": alpha_rolling_2,
                    "alpha_normalize_k": alpha_normalize_k,
                    "alpha_score_window_ratio": alpha_score_window_ratio,
                },
            },
            "backtest": {
                "initial_capital": initial_capital,
                "rebalancing_months": sorted(rebalancing_months),
                "max_assets_per_category": max_assets_per_category,
                "risk_benchmarks": risk_benchmarks,
                "benchmark_dates": [
                    (dr["start"].isoformat(), dr["end"].isoformat())
                    for dr in st.session_state.get("cb_date_ranges", [])
                ],
            },
            "asset_universe": edited_assets,
        }

        # Validate with Pydantic
        try:
            config_obj = Config(**new_config)
            st.session_state.config_dict = new_config
            st.session_state.config_obj = config_obj
            st.success("Config validated successfully!")
            # Show YAML preview
            st.subheader("Generated config.yaml")
            yaml_str = yaml.dump(new_config, sort_keys=False, default_flow_style=False)
            st.code(yaml_str, language="yaml")
            # Offer download
            st.download_button(
                "Download config.yaml",
                yaml_str,
                file_name="config.yaml",
                mime="text/yaml",
            )
        except Exception as e:
            st.error(f"Validation error: {e}")


# ===========================
# Main App Navigation
# ===========================
page = st.sidebar.radio("Go to", ["Pipeline Runner", "Config Builder"])

if page == "Config Builder":
    config_builder_page()
else:
    # ===========================
    # PAGE 1: Config & Pipeline
    # ===========================
    if not st.session_state.pipeline_run:
        st.title("RoboAdvisor Backtest Pipeline")
        st.write(
            "Upload a configuration file (YAML) to run the backtesting pipeline, or use the default config."
        )
        # Link to config builder
        st.markdown(
            ":point_right: **Need to customize your config?** Use the **Config Builder** from the sidebar."
        )

        uploaded_file = st.file_uploader(
            "Upload Config YAML", type=["yaml", "yml"], key="pipeline_upload"
        )
        use_default = st.checkbox(
            "Use default config (lib/default-config.yaml)", value=True
        )

        # Option to use config from builder if available
        if st.session_state.config_dict is not None:
            use_builder_config = st.checkbox(
                "Use config from Config Builder", value=False
            )
        else:
            use_builder_config = False

        st.write("#### Force Options")
        col1, col2 = st.columns(2)
        with col1:
            force_download = st.checkbox("Force re-download of data", value=False)
        with col2:
            force_recalc = st.checkbox(
                "Force re-calculation of CAS scores", value=False
            )
        with col1:
            force_backtest = st.checkbox("Force re-execution of backtest", value=False)

        if st.button("Run Backtest Pipeline", type="primary"):
            if use_builder_config and st.session_state.config_dict is not None:
                config = Config(**st.session_state.config_dict)
                config.config_hash = get_config_hash(config)
            elif use_default:
                config_path = Path("lib/default-config.yaml")
                if not config_path.exists():
                    st.error(f"Default config not found at {config_path}")
                    st.stop()
                config = load_config_file(config_path)
            elif uploaded_file is not None:
                yaml_str = uploaded_file.read().decode("utf-8")
                try:
                    config = load_config_from_yaml(yaml_str)
                except Exception as e:
                    st.error(f"Failed to parse config: {e}")
                    st.stop()
            else:
                st.error(
                    "Please upload a config file, check the default config option, or use the Config Builder."
                )
                st.stop()

            st.session_state.config = config

            # Initialize RoboAdvisor
            with st.spinner("Initializing RoboAdvisor..."):
                ra = RoboAdvisor(config=config)

            # Run pipeline with progress
            with st.spinner("Downloading data (may take a while)..."):
                try:
                    ra.download_data(force=force_download)
                except Exception as e:
                    st.error(f"Data download failed: {e}")
                    st.stop()

            with st.spinner("Calculating CAS scores..."):
                try:
                    ra.calculate_cas(force=force_recalc)
                except Exception as e:
                    st.error(f"CAS calculation failed: {e}")
                    st.stop()

            with st.spinner("Running backtest..."):
                try:
                    ra.backtest(force=force_backtest)
                except Exception as e:
                    st.error(f"Backtest failed: {e}")
                    st.stop()

            st.session_state.backtest_results = ra._backtest_results
            st.session_state.ra = ra
            st.session_state.pipeline_run = True
            logger.info("Pipeline completed")
            st.rerun()

    # ===========================
    # PAGE 2: Results
    # ===========================
    else:
        st.title("Backtest Results")

        # Option to run new backtest
        if st.button("Run New Backtest"):
            st.session_state.pipeline_run = False
            st.session_state.backtest_results = None
            st.session_state.config = None
            st.rerun()

        logger.info("Results: ", st.session_state.backtest_results)
        config = st.session_state.config
        results_list = st.session_state.backtest_results

        # Benchmark date range selector
        benchmark_dates = config.backtest.benchmark_dates
        date_options = [
            f"{start.strftime('%Y-%m-%d')} to {end.strftime('%Y-%m-%d')}"
            for start, end in benchmark_dates
        ]
        selected_idx = st.selectbox(
            "Select Benchmark Date Range",
            range(len(date_options)),
            format_func=lambda x: date_options[x],
            index=0,
        )

        results_for_benchmark = results_list[selected_idx]

        tab1, tab2, tab3 = st.tabs(["All", "Risk Profile", "CAS"])

        # =====================
        # TAB 1: All Portfolios
        # =====================
        with tab1:
            st.subheader("All Risk Profiles - Portfolio Value Over Time")
            fig = go.Figure()
            for risk_profile in RiskProfiles:
                if (
                    risk_profile in results_for_benchmark
                    and results_for_benchmark[risk_profile] is not None
                ):
                    portfolio_df, _, _, _, _ = results_for_benchmark[risk_profile]
                    fig.add_trace(
                        go.Scatter(
                            x=portfolio_df["date"],
                            y=portfolio_df["portfolio_value"],
                            mode="lines",
                            name=risk_profile.value,
                        )
                    )

            # Add custom portfolio if available
            if st.session_state.custom_portfolio_weights is not None:
                custom_weights = st.session_state.custom_portfolio_weights
                # Compute weighted portfolio
                weighted_values = None
                for risk_profile, weight in custom_weights.items():
                    if weight > 0 and risk_profile in results_for_benchmark:
                        portfolio_df, _, _, _, _ = results_for_benchmark[risk_profile]
                        if weighted_values is None:
                            weighted_values = portfolio_df[
                                ["date", "portfolio_value"]
                            ].copy()
                            weighted_values["portfolio_value"] = (
                                weighted_values["portfolio_value"] * weight
                            )
                        else:
                            weighted_values["portfolio_value"] += (
                                portfolio_df["portfolio_value"].values * weight
                            )

                if weighted_values is not None:
                    fig.add_trace(
                        go.Scatter(
                            x=weighted_values["date"],
                            y=weighted_values["portfolio_value"],
                            mode="lines",
                            name="Your Portfolio",
                            line=dict(dash="dash", width=3),
                        )
                    )

            fig.update_layout(
                xaxis_title="Date",
                yaxis_title="Portfolio Value ($)",
                hovermode="x unified",
            )
            st.plotly_chart(fig, use_container_width=True)

            st.write("---")
            st.subheader("Risk Profile Questionnaire")
            st.write(
                "Answer the following questions to get a personalized portfolio allocation "
                "based on your risk profile. The allocation will be a weighted combination of the five core portfolios."
            )

            with st.form("questionnaire_form"):
                col1, col2 = st.columns(2)
                with col1:
                    investment_horizon = st.selectbox(
                        "Investment Horizon (Years)",
                        options=[1, 3, 5, 10, 15, 20, 25, 30],
                        format_func=lambda x: (
                            f"{x}+ years" if x >= 10 else f"{x} years"
                        ),
                        index=2,  # default 5 years
                    )
                with col2:
                    age = st.number_input(
                        "Your Age",
                        min_value=18,
                        max_value=100,
                        value=35,
                        step=1,
                    )

                primary_goal = st.selectbox(
                    "Primary Investment Goal",
                    options=[
                        "Capital Preservation",
                        "Income Generation",
                        "Balanced Growth",
                        "Aggressive Growth",
                        "Maximum Returns",
                    ],
                    index=2,
                )

                risk_appetite = st.selectbox(
                    "What level of drawdown can you tolerate?",
                    options=[5, 10, 15, 20, 25, 30],
                    format_func=lambda x: f"{x}% drawdown",
                    index=3,
                )

                submitted = st.form_submit_button("Calculate My Portfolio")

            if submitted:
                # Calculate weights
                weights = calculate_portfolio_weights(
                    investment_horizon_years=investment_horizon,
                    primary_goal=primary_goal,
                    risk_appetite_drawdown=risk_appetite,
                    age=age,
                )
                st.session_state.custom_portfolio_weights = weights

                # Compute custom portfolio value
                weighted_values = None
                for risk_profile, weight in weights.items():
                    if weight > 0 and risk_profile in results_for_benchmark:
                        portfolio_df, _, _, _, _ = results_for_benchmark[risk_profile]
                        if weighted_values is None:
                            weighted_values = portfolio_df[
                                ["date", "portfolio_value"]
                            ].copy()
                            weighted_values["portfolio_value"] = (
                                weighted_values["portfolio_value"] * weight
                            )
                        else:
                            weighted_values["portfolio_value"] += (
                                portfolio_df["portfolio_value"].values * weight
                            )

                if weighted_values is not None:
                    st.session_state.custom_portfolio_df = weighted_values
                else:
                    st.session_state.custom_portfolio_df = None

                st.rerun()

            # Display custom portfolio weights if available
            if st.session_state.custom_portfolio_weights is not None:
                st.write("### Your Personalized Portfolio Allocation")
                weights_df = pd.DataFrame(
                    [
                        {
                            "Risk Profile": rp.value,
                            "Weight": f"{weight:.1%}",
                        }
                        for rp, weight in st.session_state.custom_portfolio_weights.items()
                    ]
                )
                st.table(weights_df)

                # Option to reset
                if st.button("Reset Questionnaire"):
                    st.session_state.custom_portfolio_weights = None
                    st.session_state.custom_portfolio_df = None
                    st.rerun()

        # =============================
        # TAB 2: Individual Risk Profile
        # =============================
        with tab2:
            st.subheader("Individual Risk Profile Analysis")
            # Filter available risk profiles for this benchmark
            available_profiles = [
                rp.value
                for rp in RiskProfiles
                if rp in results_for_benchmark and results_for_benchmark[rp] is not None
            ]

            if not available_profiles:
                st.error("No results available for the selected benchmark period.")
            else:
                selected_risk = st.selectbox("Select Risk Profile", available_profiles)
                risk_profile = next(
                    rp for rp in RiskProfiles if rp.value == selected_risk
                )

                (
                    portfolio_df,
                    portfolio_at,
                    portfolio_metrics,
                    comparison_df,
                    comparison_metrics,
                ) = results_for_benchmark[risk_profile]

                # 1. Portfolio vs Benchmark value
                st.write("### Portfolio vs Benchmark Value")
                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=portfolio_df["date"],
                        y=portfolio_df["portfolio_value"],
                        mode="lines",
                        name="Portfolio",
                    )
                )
                if comparison_df is not None and "value" in comparison_df.columns:
                    fig.add_trace(
                        go.Scatter(
                            x=comparison_df["date"],
                            y=comparison_df["value"],
                            mode="lines",
                            name="Benchmark",
                        )
                    )
                fig.update_layout(
                    xaxis_title="Date", yaxis_title="Value ($)", hovermode="x unified"
                )
                st.plotly_chart(fig, use_container_width=True)

                # 2. Holdings Heatmap
                st.write("### Holdings Over Time (Weights)")
                if portfolio_at:
                    # Convert portfolio_at to DataFrame: rows = rebalancing dates, columns = tickers, values = weight
                    dates = list(portfolio_at.keys())
                    all_tickers = set()
                    for holdings in portfolio_at.values():
                        for _, ticker in holdings:
                            all_tickers.add(ticker)
                    # Create mapping from ticker to category for sorting
                    ticker_to_category = {
                        asset.ticker: asset.asset_category
                        for asset in config.asset_universe
                    }
                    # Sort tickers by category (alphabetical by category value) then by ticker
                    all_tickers = sorted(
                        all_tickers,
                        key=lambda t: (
                            ticker_to_category.get(
                                t, AssetCategories.UNINVESTABLE
                            ).value,
                            t,
                        ),
                    )

                    heatmap_data = []
                    for d in dates:
                        holdings_dict = {ticker: 0.0 for ticker in all_tickers}
                        for weight, ticker in portfolio_at[d]:
                            holdings_dict[ticker] = weight
                        heatmap_data.append(holdings_dict)
                    heatmap_df = pd.DataFrame(heatmap_data, index=dates)
                    heatmap_df = heatmap_df.sort_index()

                    # Format dates for display
                    y_labels = [
                        (
                            d.strftime("%Y-%m-%d")
                            if isinstance(d, (date, datetime))
                            else str(d)
                        )
                        for d in heatmap_df.index
                    ]

                    fig = go.Figure(
                        data=go.Heatmap(
                            z=heatmap_df.values,
                            x=heatmap_df.columns,
                            y=y_labels,
                            colorscale="Plasma",
                            zmid=0.1,
                            colorbar=dict(title="Weight"),
                        ),
                    )
                    fig.update_layout(
                        xaxis_title="Ticker",
                        yaxis_title="Rebalancing Date",
                        height=400 + len(dates) * 30,
                    )

                    # Add category labels at the top with vertical borders
                    # Compute category spans
                    categories = []
                    current_cat = None
                    start_idx = None
                    for idx, ticker in enumerate(all_tickers):
                        cat = ticker_to_category.get(ticker)
                        if cat != current_cat:
                            if current_cat is not None:
                                categories.append((current_cat, start_idx, idx - 1))
                            current_cat = cat
                            start_idx = idx
                    if current_cat is not None:
                        categories.append(
                            (current_cat, start_idx, len(all_tickers) - 1)
                        )

                    # Add vertical separator lines between category groups
                    for cat, start, end in categories:
                        # left border of group (except first group overlaps with previous right border)
                        fig.add_vline(x=start - 0.5, line_width=1, line_color="black")
                        # right border of group
                        fig.add_vline(x=end + 0.5, line_width=1, line_color="black")

                    # Add annotations for each category group at the top
                    for cat, start, end in categories:
                        mid = (start + end) / 2
                        fig.add_annotation(
                            x=mid,
                            y=1.02,  # above the plot area
                            xref="x",
                            yref="paper",
                            text=cat.value if cat else "Unknown",
                            showarrow=False,
                            font=dict(size=10, color="black"),
                            align="center",
                            xanchor="center",
                            yanchor="bottom",
                            bgcolor="white",
                            bordercolor="black",
                            borderwidth=1,
                            borderpad=2,
                        )

                    # Increase top margin to accommodate labels
                    fig.update_layout(margin=dict(t=60))

                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("No holdings data available.")

                # 3. Static Metrics Table
                st.write("### Static Metrics Comparison")
                if portfolio_metrics and comparison_metrics:
                    metrics_df = pd.DataFrame(
                        {
                            "Metric": [
                                "Total Return",
                                "Annualized Return",
                                "Max Drawdown",
                                "Sharpe Ratio",
                                "Skewness",
                                "Kurtosis",
                            ],
                            "Portfolio": [
                                f"{portfolio_metrics.total_return:.2%}",
                                f"{portfolio_metrics.annualized_returns:.2%}",
                                f"{portfolio_metrics.max_drawdown:.2%}",
                                f"{portfolio_metrics.sharpe_ratio:.2f}",
                                f"{portfolio_metrics.skewness:.2f}",
                                f"{portfolio_metrics.kurtosis:.2f}",
                            ],
                            "Benchmark": [
                                f"{comparison_metrics.total_return:.2%}",
                                f"{comparison_metrics.annualized_returns:.2%}",
                                f"{comparison_metrics.max_drawdown:.2%}",
                                f"{comparison_metrics.sharpe_ratio:.2f}",
                                f"{comparison_metrics.skewness:.2f}",
                                f"{comparison_metrics.kurtosis:.2f}",
                            ],
                        }
                    )
                    st.table(metrics_df)
                elif portfolio_metrics and not comparison_metrics:
                    st.warning("Benchmark metrics not available.")
                    # Show only portfolio metrics
                    metrics_df = pd.DataFrame(
                        {
                            "Metric": [
                                "Total Return",
                                "Annualized Return",
                                "Max Drawdown",
                                "Sharpe Ratio",
                                "Skewness",
                                "Kurtosis",
                            ],
                            "Portfolio": [
                                f"{portfolio_metrics.total_return:.2%}",
                                f"{portfolio_metrics.annualized_returns:.2%}",
                                f"{portfolio_metrics.max_drawdown:.2%}",
                                f"{portfolio_metrics.sharpe_ratio:.2f}",
                                f"{portfolio_metrics.skewness:.2f}",
                                f"{portfolio_metrics.kurtosis:.2f}",
                            ],
                        }
                    )
                    st.table(metrics_df)
                else:
                    st.error("Failed to compute portfolio metrics.")

                # 4. Drawdown chart
                st.write("### Drawdown Underwater")
                if "drawdown_underwater" in portfolio_df.columns:
                    fig = go.Figure()
                    fig.add_trace(
                        go.Scatter(
                            x=portfolio_df["date"],
                            y=portfolio_df["drawdown_underwater"] * 100,
                            mode="lines",
                            name="Portfolio Drawdown",
                        )
                    )
                    if (
                        comparison_df is not None
                        and "drawdown_underwater" in comparison_df.columns
                    ):
                        fig.add_trace(
                            go.Scatter(
                                x=comparison_df["date"],
                                y=comparison_df["drawdown_underwater"] * 100,
                                mode="lines",
                                name="Benchmark Drawdown",
                            )
                        )
                    fig.update_layout(
                        xaxis_title="Date",
                        yaxis_title="Drawdown (%)",
                        hovermode="x unified",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("Drawdown data not available.")

                # 5. Rolling Sharpe
                st.write("### 30-Day Rolling Sharpe Ratio")
                if "rolling_sharpe_30d" in portfolio_df.columns:
                    fig = go.Figure()
                    fig.add_trace(
                        go.Scatter(
                            x=portfolio_df["date"],
                            y=portfolio_df["rolling_sharpe_30d"],
                            mode="lines",
                            name="Portfolio Sharpe",
                        )
                    )
                    if (
                        comparison_df is not None
                        and "rolling_sharpe_30d" in comparison_df.columns
                    ):
                        fig.add_trace(
                            go.Scatter(
                                x=comparison_df["date"],
                                y=comparison_df["rolling_sharpe_30d"],
                                mode="lines",
                                name="Benchmark Sharpe",
                            )
                        )
                    fig.update_layout(
                        xaxis_title="Date",
                        yaxis_title="Sharpe Ratio",
                        hovermode="x unified",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("Rolling Sharpe data not available.")

                # 6. Rolling Volatility
                st.write("### 30-Day Rolling Volatility")
                if "rolling_vol_30d" in portfolio_df.columns:
                    fig = go.Figure()
                    fig.add_trace(
                        go.Scatter(
                            x=portfolio_df["date"],
                            y=portfolio_df["rolling_vol_30d"] * 100,
                            mode="lines",
                            name="Portfolio Volatility",
                        )
                    )
                    if (
                        comparison_df is not None
                        and "rolling_vol_30d" in comparison_df.columns
                    ):
                        fig.add_trace(
                            go.Scatter(
                                x=comparison_df["date"],
                                y=comparison_df["rolling_vol_30d"] * 100,
                                mode="lines",
                                name="Benchmark Volatility",
                            )
                        )
                    fig.update_layout(
                        xaxis_title="Date",
                        yaxis_title="Volatility (%)",
                        hovermode="x unified",
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.warning("Rolling Volatility data not available.")

        with tab3:
            st.subheader("CAS Scores by Asset Category")
            if "ra" in st.session_state and st.session_state.ra is not None:
                ra = st.session_state.ra
                config = st.session_state.config
                # Group assets by category, excluding uninvestable
                assets_by_cat = {}
                for asset in config.asset_universe:
                    if asset.asset_category == AssetCategories.UNINVESTABLE:
                        continue
                    cat = asset.asset_category
                    if cat not in assets_by_cat:
                        assets_by_cat[cat] = []
                    assets_by_cat[cat].append(asset)

                # For each category, plot CAS scores
                for category, assets in assets_by_cat.items():
                    st.write(f"#### {category.value}")
                    fig = go.Figure()
                    for asset in assets:
                        if asset.ticker in ra._history_by_ticker:
                            df = ra._history_by_ticker[asset.ticker]
                            # Ensure sorted by date
                            df = df.sort_values("date")
                            fig.add_trace(
                                go.Scatter(
                                    x=df["date"],
                                    y=df["CAS"].dropna(),
                                    mode="lines",
                                    name=asset.ticker,
                                )
                            )
                    fig.update_layout(
                        xaxis_title="Date",
                        yaxis_title="CAS Score",
                        hovermode="x unified",
                    )
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.warning("No CAS data available. Please run the pipeline first.")
