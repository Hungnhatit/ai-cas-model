import joblib
from pathlib import Path
import sys

try:
    from . import config
except ImportError:
    import config

# Lưu trữ mô hình đã tải để tránh tải lại nhiều lần
_model = None


def get_model():
    """Tải mô hình từ file (nếu chưa tải)."""
    global _model
    if _model is None:
        if not config.MODEL_PATH.exists():
            print(
                f"LỖI: Không tìm thấy file model tại {config.MODEL_PATH}",
                file=sys.stderr,
            )
            print("Bạn cần chạy 'python -m src.train' trước.", file=sys.stderr)
            return None
        print(f"Đang tải mô hình từ {config.MODEL_PATH}...")
        _model = joblib.load(config.MODEL_PATH)
    return _model


def predict_prompt_quality(prompt_text: str):
    """
    Dự đoán chất lượng của một câu lệnh (prompt) mới.
    """
    model = get_model()
    if model is None:
        return "Lỗi: Mô hình chưa được huấn luyện."

    # Dữ liệu đầu vào phải là một danh sách (list)
    input_data = [prompt_text]

    # Dự đoán
    prediction = model.predict(input_data)
    probabilities = model.predict_proba(input_data)

    # Lấy nhãn dự đoán (ví dụ: 'Tốt' hoặc 'Kém')
    label = prediction[0]

    # Lấy độ tự tin (xác suất)
    label_index = list(model.classes_).index(label)
    confidence = probabilities[0][label_index]

    return {
        "prompt": prompt_text,
        "du_doan": label,
        "do_tu_tin": f"{confidence * 100:.2f}%",
    }


if __name__ == "__main__":
    # Đây là phần để chạy thử nghiệm file này

    # Bạn có thể thay đổi các câu lệnh test ở đây
    test_prompts = [
        "Code",
        "Lập kế hoạch marketing cho sản phẩm mới ra mắt",
        "thời tiết hôm nay",
        "Viết 1 hàm python nhận vào 2 số a, b và trả về tổng của chúng",
    ]

    print("--- Chạy thử nghiệm dự đoán ---")
    for prompt in test_prompts:
        result = predict_prompt_quality(prompt)
        print(result)
