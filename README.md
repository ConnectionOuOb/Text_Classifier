# NLP Text Classifier

通用文本分類器，使用 Hugging Face Transformers 微調模型，並透過 MLflow + S3 管理訓練紀錄與模型。

## 系統架構

```
├── main.py           # 程式入口，協調各模組
├── setting.yaml      # 使用者設定檔
└── src/
    ├── setting.py    # 讀取並驗證設定檔
    ├── data.py       # 資料讀取與前處理
    ├── model.py      # 模型載入、訓練與評估
    └── mlflow.py     # MLflow 連線與模型儲存
```

## 使用方式

1. **環境設定**
   ```bash
   uv sync
   ```

2. **資料準備**
   將文本資料放入 `data/` 目錄，格式為 JSON 陣列，檔名即為類別名稱：
   ```
   data/class_a.json  # ["文本1", "文本2", ...]
   data/class_b.json
   ```

3. **設定參數** (`setting.yaml`)
   ```yaml
   model_tag: "microsoft/deberta-v3-large"
   data_path: "data"
   mlflow:
     tracking_uri: "http://your-mlflow-server:5000/"
     s3_endpoint: "http://your-minio:9000"
     account: "your-access-key"
     password: "your-secret-key"
     name: "experiment-name"
     tag: "run-tag"
   ```

4. **開始訓練**
   ```bash
   uv run main.py
   ```

## 輸出

- 訓練過程 metrics 即時同步至 MLflow
- 最終模型與 tokenizer 儲存至 S3
- 評估指標：Accuracy、MCC
