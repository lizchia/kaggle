import pandas as pd
import re
import config
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score, accuracy_score

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

# 載入資料
train_df = pd.read_csv('kaggle_trainset.csv')
train_df['label_num'] = train_df['label'].map(config.LABEL_MAPPING)
X_raw = train_df['condition'].apply(clean_text)
y = train_df['label_num']

# 特徵提取
tfidf = TfidfVectorizer(**config.VECTORIZER_CONF)
X = tfidf.fit_transform(X_raw)

# 模型與評分
conf = config.MODELS_CONF[config.MODEL_TYPE]
model = conf["class"](**conf["params"])
scoring = {
    'acc': make_scorer(accuracy_score),
    'p': make_scorer(precision_score, average='macro', zero_division=0),
    'r': make_scorer(recall_score, average='macro', zero_division=0),
    'f1': make_scorer(f1_score, average='macro', zero_division=0)
}

print(f"\n>>> 正在執行 {config.MODEL_TYPE} 的 {config.N_FOLDS}-fold 交叉驗證...")
skf = StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=42)
cv_results = cross_validate(model, X, y, cv=skf, scoring=scoring)

# 輸出表格資訊
p, r, f1 = cv_results['test_p'].mean(), cv_results['test_r'].mean(), cv_results['test_f1'].mean()
print("="*60)
print(f"【 Word 表格填寫資訊 - {config.MODEL_TYPE} 】")
print(f"Accuracy: {cv_results['test_acc'].mean():.4f}")
print(f"P/R/F1 欄位: {p:.4f} / {r:.4f} / {f1:.4f}")
print(f"訓練參數: {config.MODEL_TYPE}({conf['params']}); Tfidf({config.VECTORIZER_CONF})")
print("="*60)