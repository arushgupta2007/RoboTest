import pandas as pd
from ..models.assets import Asset
from ..models.config import Config


def get_fund_manager_rating(asset: Asset, history: pd.DataFrame, config: Config):
    if not asset.morningstar_rating:
        raise NotImplementedError

    history["fundmanager_score"] = asset.morningstar_rating * 20
