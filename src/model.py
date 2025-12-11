import torch
import tempfile
import numpy as np
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)
from sklearn.metrics import accuracy_score, matthews_corrcoef


class ModelTrainer:
    def __init__(
        self,
        model_name,
        label2id,
        id2label,
    ):
        self.model_name = model_name
        self.label2id = label2id
        self.id2label = id2label
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            use_fast=False,
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            num_labels=len(label2id),
            id2label=id2label,
            label2id=label2id,
        )

    def compute_metrics(self, eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        acc = accuracy_score(labels, predictions)
        mcc = matthews_corrcoef(labels, predictions)
        return {"accuracy": acc, "mcc": mcc}

    def tokenize_function(self, examples):
        return self.tokenizer(
            examples["text"], padding="max_length", truncation=True, max_length=512
        )

    def train(self, dataset):
        tokenized_datasets = dataset.map(self.tokenize_function, batched=True)

        with tempfile.TemporaryDirectory() as tmp_dir:
            training_args = TrainingArguments(
                output_dir=tmp_dir,
                eval_strategy="epoch",
                save_strategy="no",
                learning_rate=2e-5,
                per_device_train_batch_size=4,
                per_device_eval_batch_size=4,
                gradient_accumulation_steps=2,
                num_train_epochs=3,
                weight_decay=0.01,
                fp16=False,
                bf16=True,
                report_to="mlflow",
            )

            trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=tokenized_datasets["train"],
                eval_dataset=tokenized_datasets["validation"],
                compute_metrics=self.compute_metrics,
            )

            trainer.train()

        return trainer, tokenized_datasets["validation"]
