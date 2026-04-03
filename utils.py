"""
utils.py — 資料工具模組
負責：
  1. 讀取訓練集與測試集 CSV 檔
  2. 計算 TF-IDF 特徵矩陣
  3. 提供 K-fold 切分工具
  4. 統一的 logging 初始化
"""

import os
import logging
import configparser
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder


# ─────────────────────────────────────────────
#  Config 讀取
# ─────────────────────────────────────────────

def load_config(config_path: str = "project.conf") -> configparser.ConfigParser:
    """讀取 project.conf，回傳 ConfigParser 物件。"""
    cfg = configparser.ConfigParser()
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"找不到設定檔：{config_path}")
    cfg.read(config_path, encoding="utf-8")
    return cfg


# ─────────────────────────────────────────────
#  Logging 初始化
# ─────────────────────────────────────────────

def setup_logging(cfg: configparser.ConfigParser) -> tuple[logging.Logger, logging.Logger]:
    """
    建立 training_logger 與 error_logger。
    同時輸出至 console 與對應的 .txt 日誌檔。
    """
    log_dir = cfg.get("OUTPUT", "log_dir", fallback="logs")
    os.makedirs(log_dir, exist_ok=True)

    train_log_path = cfg.get("OUTPUT", "training_log", fallback="logs/training_log.txt")
    error_log_path = cfg.get("OUTPUT", "error_log",    fallback="logs/error_log.txt")

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s — %(message)s", "%Y-%m-%d %H:%M:%S")

    def _make_logger(name, filepath, level=logging.INFO):
        logger = logging.getLogger(name)
        logger.setLevel(level)
        if not logger.handlers:
            # 確保 log 檔的父目錄存在（即使路徑與 log_dir 不同）
            os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
            fh = logging.FileHandler(filepath, encoding="utf-8")
            fh.setFormatter(fmt)
            ch = logging.StreamHandler()
            ch.setFormatter(fmt)
            logger.addHandler(fh)
            logger.addHandler(ch)
        return logger

    train_logger = _make_logger("training", train_log_path, logging.INFO)
    error_logger = _make_logger("error",    error_log_path, logging.ERROR)

    return train_logger, error_logger


# ─────────────────────────────────────────────
#  資料讀取：CSV
# ─────────────────────────────────────────────

def load_csv(path: str, encoding: str = "utf-8") -> pd.DataFrame:
    """
    讀取單一 CSV 檔，回傳 DataFrame。
    自動嘗試 utf-8 → latin-1 fallback，避免編碼錯誤。
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到資料檔：{path}")
    try:
        return pd.read_csv(path, encoding=encoding)
    except UnicodeDecodeError:
        print(f"[警告] {path} 以 {encoding} 讀取失敗，改用 latin-1")
        return pd.read_csv(path, encoding="latin-1")


def load_data(cfg):
    encoding  = cfg.get("DATA", "encoding",  fallback="utf-8").split("#")[0].strip()
    train_csv = cfg.get("DATA", "train_csv").split("#")[0].strip()
    test_csv  = cfg.get("DATA", "test_csv" ).split("#")[0].strip()
    train_df  = load_csv(train_csv, encoding)
    test_df   = load_csv(test_csv,  encoding)
    return train_df, test_df


# ─────────────────────────────────────────────
#  特徵萃取：TF-IDF
# ─────────────────────────────────────────────

def build_tfidf(cfg: configparser.ConfigParser,
                train_texts: list[str],
                test_texts:  list[str]) -> tuple:
    """
    以 TF-IDF 將文字轉為稀疏特徵矩陣。

    Returns
    -------
    X_train_tfidf : scipy sparse matrix
    X_test_tfidf  : scipy sparse matrix
    vectorizer    : 已 fit 的 TfidfVectorizer
    """
    max_features = cfg.getint    ("PREPROCESSING", "tfidf_max_features", fallback=20000)
    ngram_raw    = cfg.get       ("PREPROCESSING", "tfidf_ngram_range",  fallback="1,2")
    sublinear_tf = cfg.getboolean("PREPROCESSING", "tfidf_sublinear_tf", fallback=True)

    ngram_min, ngram_max = [int(x.strip()) for x in ngram_raw.split(",")]

    vectorizer = TfidfVectorizer(
        max_features  = max_features,
        ngram_range   = (ngram_min, ngram_max),
        sublinear_tf  = sublinear_tf,
        strip_accents = "unicode",
        analyzer      = "word",
        token_pattern = r"\b[a-zA-Z][a-zA-Z0-9\-]{1,}\b",
    )

    X_train = vectorizer.fit_transform(train_texts)
    X_test  = vectorizer.transform(test_texts)

    return X_train, X_test, vectorizer


# ─────────────────────────────────────────────
#  標籤編碼
# ─────────────────────────────────────────────

def encode_labels(labels: pd.Series) -> tuple[np.ndarray, LabelEncoder]:
    """將原始標籤（1~5）編碼為 0-indexed，回傳 (array, LabelEncoder)。"""
    le = LabelEncoder()
    y  = le.fit_transform(labels)
    return y, le


# ─────────────────────────────────────────────
#  K-fold 切分工具
# ─────────────────────────────────────────────

def get_kfold(cfg: configparser.ConfigParser) -> StratifiedKFold:
    """依設定檔建立 StratifiedKFold，確保每 fold 類別分佈一致。"""
    n_splits     = cfg.getint    ("VALIDATION", "k_folds",      fallback=5)
    random_state = cfg.getint    ("VALIDATION", "random_state", fallback=42)
    shuffle      = cfg.getboolean("VALIDATION", "shuffle",      fallback=True)
    return StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state)


# ─────────────────────────────────────────────
#  提交檔工具
# ─────────────────────────────────────────────

def save_submission(predictions: np.ndarray,
                    label_encoder: LabelEncoder,
                    test_df: pd.DataFrame,
                    output_path: str,
                    id_column: str = "id") -> None:
    """
    將 0-indexed 預測還原為原始標籤，輸出 Kaggle 格式 CSV。
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    original_labels = label_encoder.inverse_transform(predictions)

    submission = pd.DataFrame({
        id_column : (test_df[id_column].values
                     if id_column in test_df.columns
                     else range(len(predictions))),
        "label"   : original_labels,
    })
    submission.to_csv(output_path, index=False)