import hashlib
from ..models.assets import Asset


def classify_asset(asset: Asset):
    raise NotImplementedError(":(")


def get_asset_hash(model: Asset) -> str:
    config_json = model.model_dump_json(serialize_as_any=True)
    hash_obj = hashlib.sha256(config_json.encode("utf-8"))
    return hash_obj.hexdigest()[:20]
