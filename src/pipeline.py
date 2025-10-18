from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

def create_pipeline():
    """
    Tạo một pipeline hoàn chỉnh bao gồm:
    1. Vector hóa văn bản (TF-IDF)
    2. Mô hình phân loại (SVM)
    """
    
    # Định nghĩa các bước trong pipeline
    text_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2))),  # Sử dụng cả từ đơn và cụm 2 từ
        ('clf', SVC(kernel='linear', C=1.0, probability=True, random_state=42))
    ])
    
    # Bạn có thể mở rộng bằng cách dùng GridSearchCV để tìm tham số tốt nhất
    # ví dụ:
    # params = {
    #     'tfidf__ngram_range': [(1, 1), (1, 2)],
    #     'clf__C': [0.1, 1, 10]
    # }
    # model = GridSearchCV(text_pipeline, param_grid=params, cv=3, n_jobs=-1, verbose=1)
    # return model
    
    # Hiện tại, chúng ta dùng pipeline đơn giản
    return text_pipeline