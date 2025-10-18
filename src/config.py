from pathlib import Path

# Đường dẫn gốc của dự án
BASE_DIR = Path(__file__).resolve().parent.parent

# Đường dẫn đến thư mục data
DATA_DIR = BASE_DIR / "data"
DATA_PATH = DATA_DIR / "prompts.csv"

# Đường dẫn đến thư mục lưu model
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "prompt_classifier.joblib"

# Tên các cột trong dữ liệu
FEATURE_COLUMN = "prompt_text"
TARGET_COLUMN = "label"

# Các nhãn (labels) mà mô hình sẽ phân loại
LABELS = ["Kém", "Tốt"]