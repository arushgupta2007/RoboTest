import pandas as pd
from ..models.assets import Asset
from ..models.config import Config


# TODO: Implement this
def get_proj(asset: Asset, history: pd.DataFrame, config: Config):
    history["proj_score"] = 100
