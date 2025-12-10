import mlflow
import os


class MLflowHandler:
    def __init__(self, tracking_uri, s3_endpoint, account, password, experiment_name):
        self.tracking_uri = tracking_uri
        self.s3_endpoint = s3_endpoint
        self.account = account
        self.password = password
        self.experiment_name = experiment_name
        self._setup_env()
        self._setup_mlflow()

    def _setup_env(self):
        if self.s3_endpoint:
            os.environ["MLFLOW_S3_ENDPOINT_URL"] = self.s3_endpoint
        if self.account:
            os.environ["AWS_ACCESS_KEY_ID"] = self.account
        if self.password:
            os.environ["AWS_SECRET_ACCESS_KEY"] = self.password

    def _setup_mlflow(self):
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment_name)

    def start_run(self, run_name=None):
        return mlflow.start_run(run_name=run_name)

    def log_metrics(self, metrics):
        mlflow.log_metrics(metrics)

    def log_params(self, params):
        mlflow.log_params(params)

    def log_model(self, model, tokenizer, artifact_path="model"):
        components = {
            "model": model,
            "tokenizer": tokenizer,
        }
        mlflow.transformers.log_model(
            transformers_model=components,
            artifact_path=artifact_path,
        )
