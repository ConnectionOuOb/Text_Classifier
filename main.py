from src.setting import Settings
from src.data import DataProcessor
from src.model import ModelTrainer
from src.mlflow import MLflowHandler


def main():
    settings = Settings()
    print(f"Loaded config for model: {settings.model_name}")

    data_processor = DataProcessor(settings.data_path)
    dataset, label2id, id2label = data_processor.load_data()
    print(f"Data loaded. Labels: {label2id}")

    mlflow_cfg = settings.mlflow_config
    mlflow_handler = MLflowHandler(
        tracking_uri=mlflow_cfg.tracking_uri,
        s3_endpoint=mlflow_cfg.s3_endpoint,
        account=mlflow_cfg.account,
        password=mlflow_cfg.password,
        experiment_name=mlflow_cfg.name,
    )

    trainer_wrapper = ModelTrainer(settings.model_name, label2id, id2label)

    with mlflow_handler.start_run(run_name=mlflow_cfg.tag):
        mlflow_handler.log_params(
            {
                "model_name": settings.model_name,
                "data_path": settings.data_path,
                "labels": str(label2id),
            }
        )

        print("Starting training...")
        trainer, val_dataset = trainer_wrapper.train(dataset)

        eval_result = trainer.evaluate(val_dataset)
        print(f"Evaluation result: {eval_result}")

        mlflow_handler.log_metrics(eval_result)

        print("Saving model to MLflow (S3)...")
        mlflow_handler.log_model(trainer.model, trainer_wrapper.tokenizer)

    print("Training pipeline completed successfully.")


if __name__ == "__main__":
    main()
