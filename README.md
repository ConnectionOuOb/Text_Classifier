# NLP Text Classifier

這是一個通用的文本分類器專案，使用 Hugging Face Transformers 與 MLflow 進行模型訓練與管理。

## 系統架構

- `main.py`: 程式入口，負責協調資料讀取、模型訓練與 MLflow 紀錄。
- `src/setting.py`: 負責讀取與解析 `setting.yaml` 設定檔。
- `src/data.py`: 負責讀取 `data/` 目錄下的 JSON 資料，並轉換為訓練所需的格式。
- `src/model.py`: 封裝 Hugging Face 模型載入、訓練與評估邏輯。
- `src/mlflow.py`: 處理 MLflow 的連線設定、實驗追蹤與模型儲存。

## 使用方式

1. **環境設定**
   確保已安裝 `uv` 套件管理工具。
   ```bash
   uv sync
   ```

2. **資料準備**
   將文本資料放入 `data/` 目錄中，格式為 JSON 陣列，檔名即為類別名稱：
   - `data/class_a.json`
   - `data/class_b.json`

   內容範例：
   ```json
   ["文本內容1", "文本內容2", ...]
   ```

3. **設定參數**
   編輯 `setting.yaml` 設定模型名稱與 MLflow 參數。

4. **開始訓練**
   ```bash
   uv run main.py
   ```

## 輸出

- 訓練過程與最終模型會自動上傳至設定的 MLflow 伺服器。
- 包含 Accuracy 與 MCC 等評估指標。

