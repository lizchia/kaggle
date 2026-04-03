import pandas as pd
import re
import csv
import config
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score, accuracy_score

# 1. 讀取設定
conf = config.MODELS_CONF[config.MODEL_TYPE]
model_class = conf["class"]
model_params = conf["params"]
filename = f"submission_{config.MODEL_TYPE}_k{config.N_FOLDS}_{config.CURRENT_DATE}.csv"

# 2. 讀取資料
train_df = pd.read_csv('kaggle_trainset.csv')
test_df = pd.read_csv('kaggle_testset.csv')
submission_df = pd.read_csv('kaggle_testset_submission.csv')

# 3. 正解映射 (1-5 版)
mapping = {
    'neoplasms': 1, 
    'digestive system diseases': 2, 
    'nervous system diseases': 3, 
    'cardiovascular diseases': 4, 
    'general pathological conditions': 5
}
train_df['label_num'] = train_df['label'].map(mapping)

# 4. 前處理
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text) # 保留數字
    text = re.sub(r'\s+', ' ', text).strip()
    return text

train_df['clean_text'] = train_df['condition'].apply(clean_text)
test_df['clean_text'] = test_df['condition'].apply(clean_text)

# 5. 特徵提取
tfidf = TfidfVectorizer(**config.VECTORIZER_CONF)
X_train = tfidf.fit_transform(train_df['clean_text'])
y_train = train_df['label_num']
X_test = tfidf.transform(test_df['clean_text'])

# 6. 初始化模型與評分
model = model_class(**model_params)
scoring = {
    'accuracy': make_scorer(accuracy_score),
    'precision_macro': make_scorer(precision_score, average='macro', zero_division=0),
    'recall_macro': make_scorer(recall_score, average='macro', zero_division=0),
    'f1_macro': make_scorer(f1_score, average='macro', zero_division=0)
}

skf = StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=42)
cv_results = cross_validate(model, X_train, y_train, cv=skf, scoring=scoring)

# 7. 輸出實驗紀錄資訊 (填寫 Word 用)
print("\n" + "="*80)
print(f"【 實驗紀錄輸出 - {config.MODEL_TYPE} 】")
print(f"K-fold 設定: {config.N_FOLDS}")
print(f"1. Accuracy: {cv_results['test_accuracy'].mean():.4f}")

p_mean = cv_results['test_precision_macro'].mean()
r_mean = cv_results['test_recall_macro'].mean()
f1_mean = cv_results['test_f1_macro'].mean()

print(f"2. Average-Macro Precision: {p_mean:.4f}")
print(f"3. Average-Macro Recall:    {r_mean:.4f}")
print(f"4. Average-Macro F1:        {f1_mean:.4f}")
print(f"\n--- 直接複製到 Word 欄位 (P/R/F1) ---")
print(f"{p_mean:.4f} / {r_mean:.4f} / {f1_mean:.4f}")
print(f"\n5. 上傳檔名: {filename}")
print(f"6. 訓練參數: {config.MODEL_TYPE}({model_params}); Tfidf({config.VECTORIZER_CONF})")
print("="*80 + "\n")

# 8. 產生預測檔案
model.fit(X_train, y_train)
submission_df['label'] = model.predict(X_test).astype(int)
# 確保 index 不加引號，label 也不加引號 (數字標籤通常最安全)
submission_df.to_csv(filename, index=False)
print(f"🎉 檔案已儲存: {filename}")