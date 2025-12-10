import json
import glob
import os
import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from pathlib import Path


class DataProcessor:
    def __init__(self, data_path):
        self.data_path = data_path
        self.label2id = {}
        self.id2label = {}

    def load_data(self):
        data = []
        labels = []

        json_files = glob.glob(os.path.join(self.data_path, "*.json"))

        for file_path in json_files:
            label_name = Path(file_path).stem
            if label_name not in self.label2id:
                label_id = len(self.label2id)
                self.label2id[label_name] = label_id
                self.id2label[label_id] = label_name

            with open(file_path, "r", encoding="utf-8") as f:
                texts = json.load(f)

            for text in texts:
                data.append(text)
                labels.append(self.label2id[label_name])

        df = pd.DataFrame({"text": data, "label": labels})

        train_df, val_df = train_test_split(
            df, test_size=0.2, random_state=42, stratify=df["label"]
        )

        train_dataset = (
            Dataset.from_pandas(train_df).remove_columns(["__index_level_0__"])
            if "__index_level_0__" in train_df
            else Dataset.from_pandas(train_df)
        )
        val_dataset = (
            Dataset.from_pandas(val_df).remove_columns(["__index_level_0__"])
            if "__index_level_0__" in val_df
            else Dataset.from_pandas(val_df)
        )

        return (
            DatasetDict({"train": train_dataset, "validation": val_dataset}),
            self.label2id,
            self.id2label,
        )
