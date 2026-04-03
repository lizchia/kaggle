import pandas as pd
import re
import config
from sklearn.feature_extraction.text import TfidfVectorizer

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

# 載入資料
train_df = pd.read_csv('kaggle_trainset.csv')
test_df = pd.read_csv('kaggle_testset.csv')
sub_df = pd.read_csv('kaggle_testset_submission.csv')

# 標籤與前處理
train_df['label_num'] = train_df['label'].map(config.LABEL_MAPPING)
X_train_raw = train_df['condition'].apply(clean_text)
y_train = train_df['label_num']
X_test_raw = test_df['condition'].apply(clean_text)

# 特徵提取
tfidf = TfidfVectorizer(**config.VECTORIZER_CONF)
X_train = tfidf.fit_transform(X_train_raw)
X_test = tfidf.transform(X_test_raw)

# 訓練最終模型
conf = config.MODELS_CONF[config.MODEL_TYPE]
model = conf["class"](**conf["params"])
model.fit(X_train, y_train)

# 預測並儲存
filename = f"submission_{config.MODEL_TYPE}_k{config.N_FOLDS}_{config.CURRENT_DATE}.csv"
sub_df['label'] = model.predict(X_test).astype(int)
sub_df.to_csv(filename, index=False)

print(f"\n✅ 預測完成！已產生上傳檔：{filename}")
