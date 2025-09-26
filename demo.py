import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

# ⚡ Đọc dữ liệu bằng fastparquet
parquet_path = r"C:\Users\admin\Downloads\0000.parquet"
df = pd.read_parquet(parquet_path, engine="fastparquet")

print("✅ Đọc dữ liệu thành công!")
print("📊 Xem dữ liệu mẫu:")
print(df.head())

# Tách cột dữ liệu
X_texts = df['sentence'].astype(str)
y_labels = df['sentiment'].astype(int)

# Pipeline: TF-IDF + Logistic Regression
pipeline = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', LogisticRegression(max_iter=1000))
])

# Đánh giá bằng Cross-Validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']

scores = cross_validate(
    pipeline,
    X_texts,
    y_labels,
    cv=cv,
    scoring=scoring,
    return_train_score=False
)

# In kết quả
print("\n📌 Kết quả đánh giá:")
for metric in scoring:
    print(f"{metric}: {scores['test_' + metric].mean():.4f}")
