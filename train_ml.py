"""
train_bertGCN.py — 主程式
功能：
  1. 讀取 project.conf 與 .pkl 資料
  2. TF-IDF 特徵萃取
  3. K-fold 交叉驗證：訓練五大基礎分類器
  4. 蒐集各 fold 的 soft-probability，進行預測融合 (Voting Ensemble)
  5. 選出最佳模型，對測試集推論並輸出 Kaggle 提交檔
  6. 所有指標寫入 logs/training_log.txt，例外寫入 logs/error_log.txt

使用方式：
  python train_bertGCN.py                        # 使用預設 project.conf
  python train_bertGCN.py --config my.conf       # 指定設定檔
  python train_bertGCN.py --model svm            # 只跑單一模型
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import sys
import time
import pickle
import csv
import argparse
import traceback
import numpy as np
import pandas as pd

from datetime import datetime
from sklearn.naive_bayes        import MultinomialNB
from sklearn.linear_model       import LogisticRegression
from sklearn.tree               import DecisionTreeClassifier
from sklearn.neighbors          import KNeighborsClassifier
from sklearn.svm                import LinearSVC
from sklearn.calibration        import CalibratedClassifierCV   # 讓 LinearSVC 支援 predict_proba
from sklearn.ensemble           import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics            import (accuracy_score,
                                        f1_score,
                                        precision_score,
                                        recall_score,
                                        classification_report)

import utils  # 同目錄下的 utils.py


# ═══════════════════════════════════════════════
#  1. 解析命令列引數
# ═══════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(description="Traditional ML Classifier Training")
    parser.add_argument("--config", default="project.conf", help="設定檔路徑")
    parser.add_argument("--model",  default="all",
                        choices=["all","naive_bayes","logistic_regression",
                                 "decision_tree","knn","svm"],
                        help="指定只跑單一模型（預設 all）")
    parser.add_argument("--predict_only", action="store_true",
                        help="跳過訓練，載入 best_model.pkl 直接預測")
    return parser.parse_args()


# ═══════════════════════════════════════════════
#  2. 模型工廠：依設定檔建立各分類器
# ═══════════════════════════════════════════════

def build_models(cfg) -> dict:
    """
    回傳 {model_name: sklearn_estimator} 的字典。
    LinearSVC 不支援 predict_proba，因此用 CalibratedClassifierCV 包裝。
    """
    models = {}

    if cfg.getboolean("MODELS", "naive_bayes", fallback=True):
        alpha = cfg.getfloat("NAIVE_BAYES", "alpha", fallback=1.0)
        models["naive_bayes"] = MultinomialNB(alpha=alpha)

    if cfg.getboolean("MODELS", "logistic_regression", fallback=True):
        models["logistic_regression"] = LogisticRegression(
            C           = cfg.getfloat("LOGISTIC_REGRESSION", "C",        fallback=1.0),
            max_iter    = cfg.getint  ("LOGISTIC_REGRESSION", "max_iter", fallback=1000),
            solver      = cfg.get    ("LOGISTIC_REGRESSION", "solver",   fallback="lbfgs"),
            random_state= 42,
            n_jobs      = -1,
        )

    if cfg.getboolean("MODELS", "decision_tree", fallback=True):
        raw_depth = cfg.get("DECISION_TREE", "max_depth", fallback="20")
        max_depth = None if raw_depth.lower() == "none" else int(raw_depth)
        models["decision_tree"] = DecisionTreeClassifier(
            max_depth        = max_depth,
            min_samples_split= cfg.getint("DECISION_TREE", "min_samples_split", fallback=2),
            criterion        = cfg.get   ("DECISION_TREE", "criterion",         fallback="gini"),
            random_state     = 42,
        )

    if cfg.getboolean("MODELS", "knn", fallback=True):
        models["knn"] = KNeighborsClassifier(
            n_neighbors = cfg.getint("KNN", "n_neighbors", fallback=7),
            weights     = cfg.get  ("KNN", "weights",     fallback="distance"),
            metric      = cfg.get  ("KNN", "metric",      fallback="cosine"),
            n_jobs      = -1,
        )

    if cfg.getboolean("MODELS", "svm", fallback=True):
        base_svm = LinearSVC(
            C        = cfg.getfloat("SVM", "C",        fallback=1.0),
            max_iter = cfg.getint  ("SVM", "max_iter", fallback=5000),
        )
        # CalibratedClassifierCV 讓 SVM 也能輸出機率，方便後續 soft-voting
        models["svm"] = CalibratedClassifierCV(base_svm, cv=3)

    # ── Your Methods ──────────────────────────────────────────
    if cfg.getboolean("MODELS", "random_forest", fallback=False):
        models["random_forest"] = RandomForestClassifier(
            n_estimators = cfg.getint  ("RANDOM_FOREST", "n_estimators", fallback=300),
            max_depth    = None,
            max_features = cfg.get    ("RANDOM_FOREST", "max_features", fallback="sqrt"),
            n_jobs       = -1,
            random_state = 42,
        )

    if cfg.getboolean("MODELS", "gradient_boosting", fallback=False):
        models["gradient_boosting"] = GradientBoostingClassifier(
            n_estimators  = cfg.getint  ("GRADIENT_BOOSTING", "n_estimators",  fallback=200),
            learning_rate = cfg.getfloat("GRADIENT_BOOSTING", "learning_rate", fallback=0.1),
            max_depth     = cfg.getint  ("GRADIENT_BOOSTING", "max_depth",     fallback=5),
            random_state  = 42,
        )

    return models


# ═══════════════════════════════════════════════
#  3. 單一模型的 K-fold 訓練與評估
# ═══════════════════════════════════════════════

def train_kfold(model_name: str,
                model,
                X_train,
                y_train: np.ndarray,
                kfold,
                train_logger,
                error_logger) -> dict:
    """
    執行 K-fold 交叉驗證，回傳彙總指標與各 fold 已訓練模型列表。

    Returns
    -------
    {
        "fold_metrics"   : list of dict (每個 fold 的指標),
        "mean_acc"       : float,
        "mean_f1_macro"  : float,
        "trained_models" : list of fitted estimators (每個 fold 各一個),
        "oof_proba"      : np.ndarray shape (n_train, n_classes)  — out-of-fold 機率
    }
    """
    fold_metrics   = []
    trained_models = []
    n_classes      = len(np.unique(y_train))
    oof_proba      = np.zeros((len(y_train), n_classes))

    train_logger.info(f"{'='*60}")
    train_logger.info(f"[模型] {model_name}  開始 K-fold 訓練")
    train_logger.info(f"{'='*60}")

    for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(X_train, y_train), start=1):
        t0 = time.time()

        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]

        # ── 複製模型避免 fold 間互相汙染 ──
        import copy
        fold_model = copy.deepcopy(model)

        try:
            fold_model.fit(X_tr, y_tr)
        except MemoryError as e:
            error_logger.error(f"[OOM] {model_name} fold={fold_idx} — {e}")
            raise
        except Exception as e:
            error_logger.error(f"[ERROR] {model_name} fold={fold_idx}\n{traceback.format_exc()}")
            raise

        # ── 指標計算 ──
        y_pred   = fold_model.predict(X_val)
        acc      = accuracy_score(y_val, y_pred)
        f1_macro = f1_score(y_val, y_pred, average="macro")
        prec     = precision_score(y_val, y_pred, average="macro", zero_division=0)
        rec      = recall_score(y_val, y_pred, average="macro", zero_division=0)
        elapsed  = time.time() - t0

        fold_metrics.append({
            "fold": fold_idx, "acc": acc,
            "f1_macro": f1_macro, "precision": prec, "recall": rec,
        })
        trained_models.append(fold_model)

        # ── OOF 機率（用於 ensemble）──
        if hasattr(fold_model, "predict_proba"):
            oof_proba[val_idx] = fold_model.predict_proba(X_val)

        train_logger.info(
            f"  Fold {fold_idx}/{kfold.n_splits} | "
            f"Acc={acc:.4f}  F1={f1_macro:.4f}  "
            f"Prec={prec:.4f}  Rec={rec:.4f}  ({elapsed:.1f}s)"
        )

    # ── 彙總 ──
    mean_acc      = np.mean([m["acc"]      for m in fold_metrics])
    mean_f1_macro = np.mean([m["f1_macro"] for m in fold_metrics])
    std_f1_macro  = np.std ([m["f1_macro"] for m in fold_metrics])

    train_logger.info(f"  ── {model_name} 平均 ──")
    train_logger.info(f"  Mean Acc={mean_acc:.4f}  "
                      f"Mean F1={mean_f1_macro:.4f} ± {std_f1_macro:.4f}")

    return {
        "fold_metrics"   : fold_metrics,
        "mean_acc"       : mean_acc,
        "mean_f1_macro"  : mean_f1_macro,
        "trained_models" : trained_models,
        "oof_proba"      : oof_proba,
    }


# ═══════════════════════════════════════════════
#  4. Soft-Voting 預測融合
# ═══════════════════════════════════════════════

def ensemble_predict(results: dict, X_test) -> np.ndarray:
    """
    對所有模型的各 fold 已訓練版本做 Soft-Voting：
    平均所有 predict_proba，取 argmax 作為最終預測。

    若某模型不支援 predict_proba，改用 Hard-Voting（票數加總）。
    """
    all_proba = []  # shape list of (n_test, n_classes)

    for model_name, res in results.items():
        for fold_model in res["trained_models"]:
            if hasattr(fold_model, "predict_proba"):
                all_proba.append(fold_model.predict_proba(X_test))
            else:
                # Hard fallback：one-hot encode predictions
                preds = fold_model.predict(X_test)
                n_cls = res["oof_proba"].shape[1]
                onehot = np.eye(n_cls)[preds]
                all_proba.append(onehot)

    avg_proba  = np.mean(all_proba, axis=0)   # (n_test, n_classes)
    final_pred = np.argmax(avg_proba, axis=1)
    return final_pred


# ═══════════════════════════════════════════════
#  5. 主流程
# ═══════════════════════════════════════════════

def main():
    args = parse_args()
    cfg  = utils.load_config(args.config)
    train_logger, error_logger = utils.setup_logging(cfg)

    # ── 啟動訊息 ──
    train_logger.info("=" * 60)
    train_logger.info(f"實驗開始  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    train_logger.info(f"設定檔：{args.config}")
    train_logger.info("=" * 60)

    # ─────────────────────────────────────────
    #  5-A  載入資料
    # ─────────────────────────────────────────
    train_logger.info("載入資料中...")
    try:
        train_df, test_df = utils.load_data(cfg)
    except Exception:
        error_logger.error(f"資料載入失敗\n{traceback.format_exc()}")
        sys.exit(1)

    text_col  = cfg.get("DATA", "text_column",  fallback="abstract")
    label_col = cfg.get("DATA", "label_column", fallback="label")

    train_texts = train_df[text_col].fillna("").tolist()
    test_texts  = test_df [text_col].fillna("").tolist()

    train_logger.info(f"訓練筆數：{len(train_df)}  測試筆數：{len(test_df)}")

    # ─────────────────────────────────────────
    #  5-B  TF-IDF 特徵萃取
    # ─────────────────────────────────────────
    train_logger.info("TF-IDF 特徵萃取中...")
    try:
        X_train, X_test, vectorizer = utils.build_tfidf(cfg, train_texts, test_texts)
    except Exception:
        error_logger.error(f"TF-IDF 萃取失敗\n{traceback.format_exc()}")
        sys.exit(1)
    train_logger.info(f"特徵維度：{X_train.shape[1]}")

    # ─────────────────────────────────────────
    #  5-C  標籤編碼
    # ─────────────────────────────────────────
    y_train, label_encoder = utils.encode_labels(train_df[label_col])
    train_logger.info(f"類別數：{len(label_encoder.classes_)}  "
                      f"類別：{list(label_encoder.classes_)}")

    # ─────────────────────────────────────────
    #  5-D  predict_only 模式（跳過訓練）
    # ─────────────────────────────────────────
    best_model_path = cfg.get("OUTPUT", "best_model_path", fallback="best_model.pkl")

    if args.predict_only:
        train_logger.info("predict_only 模式：直接載入最佳模型進行預測")
        if not os.path.exists(best_model_path):
            error_logger.error(f"找不到 {best_model_path}，請先完成訓練。")
            sys.exit(1)
        with open(best_model_path, "rb") as f:
            saved = csv.load(f)
        results       = saved["results"]
        label_encoder = saved["label_encoder"]
        # 直接跳到融合預測
        final_preds = ensemble_predict(results, X_test)
        _save_submission(final_preds, label_encoder, test_df, cfg, train_logger, tag="predict_only")
        return

    # ─────────────────────────────────────────
    #  5-E  K-fold 訓練所有模型
    # ─────────────────────────────────────────
    all_models = build_models(cfg)

    # 若命令列指定單一模型，只保留該模型
    if args.model != "all":
        if args.model not in all_models:
            error_logger.error(f"模型 '{args.model}' 未在 project.conf 中啟用。")
            sys.exit(1)
        all_models = {args.model: all_models[args.model]}

    kfold   = utils.get_kfold(cfg)
    results = {}

    for model_name, model in all_models.items():
        try:
            res = train_kfold(model_name, model, X_train, y_train,
                              kfold, train_logger, error_logger)
            results[model_name] = res
        except Exception:
            error_logger.error(f"{model_name} 訓練中斷\n{traceback.format_exc()}")
            train_logger.warning(f"[跳過] {model_name} 因錯誤而略過")
            continue

    if not results:
        error_logger.error("所有模型均訓練失敗，程式結束。")
        sys.exit(1)

    # ─────────────────────────────────────────
    #  5-F  彙整排行表
    # ─────────────────────────────────────────
    train_logger.info("\n" + "=" * 60)
    train_logger.info("【模型排行】依 Mean F1-Macro 排序")
    train_logger.info("=" * 60)

    summary_rows = []
    for name, res in results.items():
        summary_rows.append({
            "Model"     : name,
            "Mean Acc"  : f"{res['mean_acc']:.4f}",
            "Mean F1"   : f"{res['mean_f1_macro']:.4f}",
        })
    summary_df = (pd.DataFrame(summary_rows)
                    .sort_values("Mean F1", ascending=False)
                    .reset_index(drop=True))
    train_logger.info("\n" + summary_df.to_string(index=False))

    # 找出最佳單一模型
    best_name = max(results, key=lambda n: results[n]["mean_f1_macro"])
    train_logger.info(f"\n最佳模型：{best_name}  "
                      f"F1={results[best_name]['mean_f1_macro']:.4f}")

    # ─────────────────────────────────────────
    #  5-G  儲存最佳模型 & 向量化器
    # ─────────────────────────────────────────
    with open(best_model_path, "wb") as f:
        pickle.dump({
            "results"       : results,
            "vectorizer"    : vectorizer,
            "label_encoder" : label_encoder,
            "best_model"    : best_name,
        }, f)
    train_logger.info(f"模型已儲存至 {best_model_path}")

    # ─────────────────────────────────────────
    #  5-H  Soft-Voting 融合預測 & 輸出提交檔
    # ─────────────────────────────────────────
    train_logger.info("Soft-Voting 融合預測中...")
    final_preds = ensemble_predict(results, X_test)
    _save_submission(final_preds, label_encoder, test_df, cfg, train_logger,
                     tag="ensemble")

    # 同時為最佳單一模型輸出一份提交檔
    best_fold_models = results[best_name]["trained_models"]
    # 以最後一個 fold 的模型做代表
    single_preds = best_fold_models[-1].predict(X_test)
    _save_submission(single_preds, label_encoder, test_df, cfg, train_logger,
                     tag=f"best_{best_name}")

    train_logger.info("=" * 60)
    train_logger.info("實驗完成！")
    train_logger.info("=" * 60)


# ─────────────────────────────────────────────
#  輔助函式：儲存提交檔並記錄
# ─────────────────────────────────────────────

def _save_submission(preds, label_encoder, test_df, cfg, train_logger, tag="submission"):
    submission_dir = cfg.get("OUTPUT", "submission_dir", fallback="submissions")
    os.makedirs(submission_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename  = f"{submission_dir}/{tag}_{timestamp}.csv"
    utils.save_submission(preds, label_encoder, test_df, filename)
    train_logger.info(f"提交檔已輸出：{filename}")


# ═══════════════════════════════════════════════
#  Entry Point
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    main()