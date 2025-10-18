import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib  # Dùng để lưu model
from pathlib import Path

# Import các biến và hàm từ các file khác
try:
    from . import config
    from .pipeline import create_pipeline
except ImportError:
    import config
    from pipeline import create_pipeline

def run_training():
    """
    Hàm chính để tải dữ liệu, huấn luyện và lưu mô hình.
    """
    print("Bắt đầu quá trình huấn luyện...")

    # 1. Tải dữ liệu
    print(f"Đang tải dữ liệu từ: {config.DATA_PATH}")
    try:
        data = pd.read_csv(config.DATA_PATH)
    except FileNotFoundError:
        print(f"LỖI: Không tìm thấy file dữ liệu tại {config.DATA_PATH}")
        print("Bạn cần tạo file 'data/prompts.csv' trước khi chạy.")
        return
    
    # Kiểm tra dữ liệu
    if data.shape[0] < 10:
        print(f"CẢNH BÁO: Dữ liệu quá ít ({data.shape[0]} mẫu). Mô hình sẽ không chính xác.")
        print("Hãy thêm ít nhất 100 mẫu dữ liệu vào 'data/prompts.csv'.")
        if data.shape[0] < 2:
            return

    X = data[config.FEATURE_COLUMN]
    y = data[config.TARGET_COLUMN]

    # 2. Phân chia dữ liệu (Train/Test split)
    print("Đang phân chia dữ liệu...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Tạo pipeline mô hình
    print("Đang tạo pipeline mô hình...")
    model = create_pipeline()

    # 4. Huấn luyện mô hình
    print("Đang huấn luyện mô hình...")
    model.fit(X_train, y_train)
    print("Huấn luyện hoàn tất!")

    # 5. Đánh giá mô hình
    print("\n--- Kết quả đánh giá trên tập Test ---")
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=config.LABELS))

    # 6. Lưu mô hình
    # Đảm bảo thư mục 'models' tồn tại
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    
    print(f"\nĐang lưu mô hình vào: {config.MODEL_PATH}")
    joblib.dump(model, config.MODEL_PATH)
    print("Lưu mô hình thành công. Hoàn tất!")

if __name__ == "__main__":
    run_training()