import os
import pandas as pd
import matplotlib.pyplot as plt

# ==============================
# 1. Tìm file parquet tự động
# ==============================
possible_paths = [
    os.path.join(os.getcwd(), "0000.parquet"),  # thư mục hiện tại
    os.path.expanduser("~/Downloads/0000.parquet")  # thư mục Downloads
]

file_path = None
for path in possible_paths:
    if os.path.exists(path):
        file_path = path
        break

if file_path is None:
    print("❌ Không tìm thấy file 0000.parquet trong thư mục hiện tại hoặc Downloads.")
    exit()
else:
    print(f"✅ Đã tìm thấy file: {file_path}")

# ==============================
# 2. Đọc dữ liệu parquet
# ==============================
df = pd.read_parquet(file_path)

# Map lại sentiment và topic để trực quan
sentiment_map = {0: "negative", 1: "neutral", 2: "positive"}
topic_map = {0: "training_program", 1: "lecturer", 2: "facility", 3: "others"}

df["sentiment"] = df["sentiment"].map(sentiment_map)
df["topic"] = df["topic"].map(topic_map)

print(df.head())
print(df["sentiment"].value_counts())
print(df["topic"].value_counts())

# ==============================
# 3. Vẽ biểu đồ
# ==============================
fig, axs = plt.subplots(2, 2, figsize=(12, 8))

# Biểu đồ cột sentiment
df["sentiment"].value_counts().plot(kind="bar", ax=axs[0, 0], color=["red", "gray", "green"])
axs[0, 0].set_title("Phân bố sentiment")
axs[0, 0].set_ylabel("Số lượng")

# Biểu đồ cột topic
df["topic"].value_counts().plot(kind="bar", ax=axs[0, 1], color="orange")
axs[0, 1].set_title("Phân bố topic")
axs[0, 1].set_ylabel("Số lượng")

# Biểu đồ tròn sentiment
df["sentiment"].value_counts().plot(kind="pie", autopct="%1.1f%%", ax=axs[1, 0], colors=["red", "gray", "green"])
axs[1, 0].set_ylabel("")
axs[1, 0].set_title("Tỉ lệ sentiment")

# Biểu đồ chồng sentiment theo topic
pd.crosstab(df["topic"], df["sentiment"]).plot(kind="bar", stacked=True, ax=axs[1, 1])
axs[1, 1].set_title("Phân bố sentiment theo từng topic")
axs[1, 1].set_ylabel("Số lượng")

plt.tight_layout()
plt.show()
