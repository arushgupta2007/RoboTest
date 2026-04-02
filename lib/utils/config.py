import os
import yaml
import hashlib
from pathlib import Path
from ..models.config import CASConfig, Config


def load_config_file(file_path: Path | None = None):
    if not file_path:
        file_path = Path(os.getenv("DEFAULT_CONFIG", "./config.yaml"))

    with open(file_path, "r") as f:
        data = yaml.safe_load(f)
        config = Config(**data)
        config.config_hash = get_config_hash(config)
        return config


def get_config_hash(model: Config) -> str:
    config_json = model.model_dump_json(serialize_as_any=True)
    hash_obj = hashlib.sha256(config_json.encode("utf-8"))
    return hash_obj.hexdigest()[:20]


def get_cas_hash(model: CASConfig) -> str:
    config_json = model.model_dump_json(serialize_as_any=True)
    hash_obj = hashlib.sha256(config_json.encode("utf-8"))
    return hash_obj.hexdigest()[:20]
