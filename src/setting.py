import yaml
from dataclasses import dataclass
from typing import Optional


@dataclass
class MLflowConfig:
    tracking_uri: str
    s3_endpoint: str
    account: str
    password: str
    name: str
    tag: str

    def __post_init__(self):
        if not self.tracking_uri:
            raise ValueError("mlflow.tracking_uri is required")
        if not self.name:
            raise ValueError("mlflow.name is required")


class Settings:
    def __init__(self, config_path="setting.yaml"):
        self.config = self._load_config(config_path)
        self._mlflow_config = self._parse_mlflow_config()

    def _load_config(self, path):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    def _parse_mlflow_config(self):
        mlflow_dict = self.config.get("mlflow", {})
        return MLflowConfig(
            tracking_uri=mlflow_dict.get("tracking_uri", ""),
            s3_endpoint=mlflow_dict.get("s3_endpoint", ""),
            account=mlflow_dict.get("account", ""),
            password=mlflow_dict.get("password", ""),
            name=mlflow_dict.get("name", ""),
            tag=mlflow_dict.get("tag", ""),
        )

    @property
    def model_name(self):
        return self.config.get("model_tag")

    @property
    def data_path(self):
        return self.config.get("data_path")

    @property
    def mlflow_config(self) -> MLflowConfig:
        return self._mlflow_config
