"""
extract_features.py — PLM 特徵萃取 → Random Forest / LR / SVM
支援：
  - BioBERT / BERT-base  → [CLS] pooling
  - GatorTron            → mean pooling（HuggingFace AutoModel）
  - Llama                → OpenAI 相容 API（chat completion 取最後 hidden state）

使用方式：
  # 萃取特徵（只需跑一次）
  python extract_features.py --mode extract --model gatortron
  python extract_features.py --mode extract --model llama

  # 用已存特徵跑 ML
  python extract_features.py --mode train --model gatortron

  # 一次完成
  python extract_features.py --mode all --model gatortron
  python extract_features.py --mode all --model llama
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "4"
import sys
import copy
import argparse
import traceback
import numpy as np
import pandas as pd
from datetime import datetime

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.linear_model    import LogisticRegression
from sklearn.svm             import LinearSVC
from sklearn.calibration     import CalibratedClassifierCV
from sklearn.ensemble        import RandomForestClassifier
from sklearn.metrics         import f1_score, accuracy_score
from sklearn.model_selection import StratifiedKFold

import utils


# ═══════════════════════════════════════════════
#  1. 命令列引數
# ═══════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(description="PLM Feature Extraction + ML")
    parser.add_argument("--config", default="project.conf")
    parser.add_argument("--model",  default="gatortron",
                        choices=["biobert", "bert", "gatortron", "llama"],
                        help="選擇要萃取特徵的 PLM")
    parser.add_argument("--mode",   default="all",
                        choices=["extract", "train", "all"],
                        help="extract=只萃取  train=只跑ML  all=兩者")
    return parser.parse_args()


# ═══════════════════════════════════════════════
#  2. HuggingFace 模型特徵萃取（BioBERT / BERT / GatorTron）
# ═══════════════════════════════════════════════

class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, max_length):
        self.enc = tokenizer(
            texts, truncation=True, padding="max_length",
            max_length=max_length, return_tensors="pt"
        )
    def __len__(self):
        return self.enc["input_ids"].shape[0]
    def __getitem__(self, idx):
        return {"input_ids"     : self.enc["input_ids"][idx],
                "attention_mask": self.enc["attention_mask"][idx]}


@torch.no_grad()
def extract_hf_features(model_name_hf: str,
                         texts: list[str],
                         cfg,
                         device,
                         logger,
                         pooling: str = "cls") -> np.ndarray:
    """
    用 HuggingFace AutoModel 萃取特徵。
    pooling = 'cls'  → 取第 0 個 token（[CLS]）
    pooling = 'mean' → attention mask 加權平均所有 token
    """
    max_length = cfg.getint("PLM", "max_length",          fallback=256)
    batch_size = cfg.getint("PLM", "feature_batch_size",  fallback=64)

    logger.info(f"載入模型：{model_name_hf}（pooling={pooling}）")
    tokenizer = AutoTokenizer.from_pretrained(model_name_hf)
    model     = AutoModel.from_pretrained(model_name_hf).to(device)
    model.eval()

    dataset = TextDataset(texts, tokenizer, max_length)
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                         num_workers=2, pin_memory=True)

    all_features = []
    for i, batch in enumerate(loader):
        input_ids  = batch["input_ids"].to(device)
        attn_mask  = batch["attention_mask"].to(device)
        outputs    = model(input_ids=input_ids, attention_mask=attn_mask)
        hidden     = outputs.last_hidden_state  # (B, seq_len, hidden)

        if pooling == "cls":
            feat = hidden[:, 0, :]             # [CLS] token
        else:
            # Mean pooling：排除 padding token
            mask_expanded = attn_mask.unsqueeze(-1).float()
            feat = (hidden * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-9)

        all_features.append(feat.cpu().numpy())
        if (i + 1) % 20 == 0:
            logger.info(f"  萃取進度：{min((i+1)*batch_size, len(texts))}/{len(texts)}")

    del model
    torch.cuda.empty_cache()

    features = np.vstack(all_features)
    logger.info(f"特徵萃取完成，shape = {features.shape}")
    return features


# ═══════════════════════════════════════════════
#  3. Llama 特徵萃取（OpenAI 相容 API）
# ═══════════════════════════════════════════════

def extract_llama_features(texts: list[str],
                            cfg,
                            logger) -> np.ndarray:
    """
    透過實驗室 OpenAI 相容 API 萃取 Llama 特徵。

    embed_mode = 'embedding'：呼叫 /v1/embeddings endpoint
    embed_mode = 'chat'     ：用 chat completion，取 logprobs 當特徵
                              （適用於不開放 embedding endpoint 的部署）
    """
    try:
        from openai import OpenAI
    except ImportError:
        logger.error("請先安裝 openai：pip install openai")
        sys.exit(1)

    api_base   = cfg.get("LLAMA", "api_base",    fallback="http://localhost:8000/v1")
    api_key    = cfg.get("LLAMA", "api_key",     fallback="dummy")
    model_name = cfg.get("LLAMA", "model_name",  fallback="llama")
    embed_mode = cfg.get("LLAMA", "embed_mode",  fallback="chat")
    prompt_pfx = cfg.get("LLAMA", "embed_prompt",
                          fallback="Represent this medical text for classification:")
    batch_size = cfg.getint("LLAMA", "batch_size", fallback=1)

    client = OpenAI(base_url=api_base, api_key=api_key)

    # ── embedding 模式（首選）──
    if embed_mode == "embedding":
        logger.info(f"Llama embedding 模式：{api_base}")
        all_features = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i: i + batch_size]
            try:
                resp = client.embeddings.create(model=model_name, input=batch)
                for item in resp.data:
                    all_features.append(item.embedding)
            except Exception:
                logger.error(f"Llama API 錯誤（batch {i}）\n{traceback.format_exc()}")
                # 遇到錯誤填零向量，避免中斷整個流程
                dim = len(all_features[0]) if all_features else 4096
                all_features.extend([np.zeros(dim).tolist()] * len(batch))

            if (i + batch_size) % 200 == 0:
                logger.info(f"  進度：{min(i+batch_size, len(texts))}/{len(texts)}")

        features = np.array(all_features, dtype=np.float32)

    # ── chat completion 模式（用 logprobs 近似特徵）──
    else:
        logger.info(f"Llama chat 模式（logprobs 特徵）：{api_base}")
        num_classes = cfg.getint("DATA", "num_classes", fallback=5)
        # 五個疾病類別的標籤 token，讓模型預測機率當特徵向量
        class_tokens = [
            "cardiovascular", "digestive", "pathological", "neoplasms", "nervous"
        ]
        system_msg = (
            "You are a medical text classifier. "
            "Given a medical abstract, classify it into one of: "
            "cardiovascular diseases, digestive system diseases, "
            "general pathological conditions, neoplasms, nervous system diseases. "
            "Reply with only the category name."
        )
        all_features = []
        for i, text in enumerate(texts):
            try:
                resp = client.chat.completions.create(
                    model      = model_name,
                    messages   = [
                        {"role": "system",  "content": system_msg},
                        {"role": "user",    "content": f"{prompt_pfx}\n\n{text}"},
                    ],
                    max_tokens = 10,
                    logprobs   = True,
                    top_logprobs = 20,
                )
                # 從 logprobs 萃取各類別 token 的機率作為特徵
                lp_content = resp.choices[0].logprobs.content
                token_lp   = {}
                if lp_content:
                    for lp_item in lp_content[0].top_logprobs:
                        token_lp[lp_item.token.strip().lower()] = np.exp(lp_item.logprob)
                feat = np.array([
                    token_lp.get(tok, 1e-10) for tok in class_tokens
                ], dtype=np.float32)

            except Exception:
                logger.error(f"Llama API 錯誤（idx={i}）\n{traceback.format_exc()}")
                feat = np.zeros(len(class_tokens), dtype=np.float32)

            all_features.append(feat)
            if (i + 1) % 200 == 0:
                logger.info(f"  進度：{i+1}/{len(texts)}")

        features = np.array(all_features, dtype=np.float32)

    logger.info(f"Llama 特徵萃取完成，shape = {features.shape}")
    return features


# ═══════════════════════════════════════════════
#  4. K-fold ML 訓練（LR / SVM / RF）
# ═══════════════════════════════════════════════

def run_ml_on_features(X_train: np.ndarray,
                        X_test:  np.ndarray,
                        y_train: np.ndarray,
                        cfg,
                        logger,
                        model_tag: str = "") -> dict:
    """
    以 PLM 特徵向量為輸入，跑 K-fold LR / SVM / RF，
    回傳最佳分類器的測試集預測結果。
    """
    k_folds      = cfg.getint    ("VALIDATION", "k_folds",      fallback=5)
    random_state = cfg.getint    ("VALIDATION", "random_state", fallback=42)
    shuffle      = cfg.getboolean("VALIDATION", "shuffle",      fallback=True)
    skf = StratifiedKFold(n_splits=k_folds, shuffle=shuffle,
                          random_state=random_state)

    rf_n   = cfg.getint("FEATURE_ML", "rf_n_estimators", fallback=300)
    rf_mf  = cfg.get   ("FEATURE_ML", "rf_max_features", fallback="sqrt")

    classifiers = {}
    if cfg.getboolean("FEATURE_ML", "use_lr",  fallback=True):
        classifiers[f"{model_tag}_lr"]  = LogisticRegression(
            C=1.0, max_iter=1000, solver="lbfgs", random_state=42, n_jobs=-1)
    if cfg.getboolean("FEATURE_ML", "use_svm", fallback=True):
        classifiers[f"{model_tag}_svm"] = CalibratedClassifierCV(
            LinearSVC(C=1.0, max_iter=5000), cv=3)
    if cfg.getboolean("FEATURE_ML", "use_rf",  fallback=True):
        classifiers[f"{model_tag}_rf"]  = RandomForestClassifier(
            n_estimators=rf_n, max_features=rf_mf,
            n_jobs=-1, random_state=42)

    best_preds    = None
    best_f1       = -1
    best_clf_name = ""
    all_results   = {}

    for clf_name, clf in classifiers.items():
        logger.info(f"{'='*55}")
        logger.info(f"[特徵ML] {clf_name}  K-fold 訓練")
        fold_f1s       = []
        trained_models = []

        for fold_idx, (tr_idx, val_idx) in enumerate(
                skf.split(X_train, y_train), start=1):
            X_tr,  X_val  = X_train[tr_idx], X_train[val_idx]
            y_tr,  y_val  = y_train[tr_idx], y_train[val_idx]

            fold_clf = copy.deepcopy(clf)
            fold_clf.fit(X_tr, y_tr)
            y_pred = fold_clf.predict(X_val)
            f1     = f1_score(y_val, y_pred, average="macro")
            acc    = accuracy_score(y_val, y_pred)
            fold_f1s.append(f1)
            trained_models.append(fold_clf)
            logger.info(f"  Fold {fold_idx}/{k_folds} | Acc={acc:.4f}  F1={f1:.4f}")

        mean_f1 = np.mean(fold_f1s)
        std_f1  = np.std(fold_f1s)
        logger.info(f"  ── {clf_name}  Mean F1 = {mean_f1:.4f} ± {std_f1:.4f}")
        all_results[clf_name] = {"mean_f1": mean_f1, "trained_models": trained_models}

        # Soft-voting 融合各 fold 預測
        all_proba = []
        for m in trained_models:
            if hasattr(m, "predict_proba"):
                all_proba.append(m.predict_proba(X_test))
        test_preds = (np.argmax(np.mean(all_proba, axis=0), axis=1)
                      if all_proba else trained_models[-1].predict(X_test))

        if mean_f1 > best_f1:
            best_f1       = mean_f1
            best_preds    = test_preds
            best_clf_name = clf_name

    logger.info(f"\n[特徵ML] 最佳：{best_clf_name}  F1={best_f1:.4f}")
    return {"best_preds"  : best_preds,
            "best_clf"    : best_clf_name,
            "best_f1"     : best_f1,
            "all_results" : all_results}


# ═══════════════════════════════════════════════
#  5. 主流程
# ═══════════════════════════════════════════════

def main():
    args = parse_args()
    cfg  = utils.load_config(args.config)
    train_logger, error_logger = utils.setup_logging(cfg)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_logger.info(f"使用裝置：{device}")

    # ── 載入資料 ──
    train_df, test_df = utils.load_data(cfg)
    text_col  = cfg.get("DATA", "text_column",  fallback="condition")
    label_col = cfg.get("DATA", "label_column", fallback="label")
    train_texts = train_df[text_col].fillna("").tolist()
    test_texts  = test_df [text_col].fillna("").tolist()
    y, label_encoder = utils.encode_labels(train_df[label_col])

    # ── 依模型選擇路徑與萃取函式 ──
    model = args.model
    if model == "gatortron":
        section       = "GATORTRON"
        model_name_hf = cfg.get(section, "model_name", fallback="UFNLP/gatortron-base")
        pooling       = cfg.get(section, "pooling",    fallback="mean")
        train_feat    = cfg.get(section, "train_features", fallback="data/gatortron_train.npy")
        test_feat     = cfg.get(section, "test_features",  fallback="data/gatortron_test.npy")
        extractor     = lambda texts, logger: extract_hf_features(
                            model_name_hf, texts, cfg, device, logger, pooling)

    elif model == "llama":
        section    = "LLAMA"
        train_feat = cfg.get(section, "train_features", fallback="data/llama_train.npy")
        test_feat  = cfg.get(section, "test_features",  fallback="data/llama_test.npy")
        extractor  = lambda texts, logger: extract_llama_features(texts, cfg, logger)

    elif model == "biobert":
        model_name_hf = cfg.get("PLM", "biobert_model",
                                 fallback="dmis-lab/biobert-base-cased-v1.2")
        train_feat = cfg.get("PLM", "biobert_features",
                              fallback="data/biobert_features.npy").replace(".npy","_train.npy")
        test_feat  = cfg.get("PLM", "biobert_features",
                              fallback="data/biobert_features.npy").replace(".npy","_test.npy")
        extractor  = lambda texts, logger: extract_hf_features(
                         model_name_hf, texts, cfg, device, logger, "cls")

    else:  # bert
        model_name_hf = cfg.get("PLM", "bert_model", fallback="bert-base-uncased")
        train_feat = cfg.get("PLM", "bert_features",
                              fallback="data/bert_features.npy").replace(".npy","_train.npy")
        test_feat  = cfg.get("PLM", "bert_features",
                              fallback="data/bert_features.npy").replace(".npy","_test.npy")
        extractor  = lambda texts, logger: extract_hf_features(
                         model_name_hf, texts, cfg, device, logger, "cls")

    # ── 步驟一：萃取特徵 ──
    if args.mode in ("extract", "all"):
        os.makedirs(os.path.dirname(os.path.abspath(train_feat)) or ".", exist_ok=True)

        train_logger.info(f"[{model}] 萃取訓練集特徵...")
        X_train_feat = extractor(train_texts, train_logger)
        np.save(train_feat, X_train_feat)
        train_logger.info(f"訓練特徵已存至 {train_feat}")

        train_logger.info(f"[{model}] 萃取測試集特徵...")
        X_test_feat = extractor(test_texts, train_logger)
        np.save(test_feat, X_test_feat)
        train_logger.info(f"測試特徵已存至 {test_feat}")

    # ── 步驟二：載入特徵 + 跑 ML ──
    if args.mode in ("train", "all"):
        if not os.path.exists(train_feat):
            error_logger.error(f"找不到特徵檔 {train_feat}，請先執行 --mode extract")
            sys.exit(1)

        train_logger.info(f"載入特徵：{train_feat}")
        X_train_feat = np.load(train_feat)
        X_test_feat  = np.load(test_feat)
        train_logger.info(f"特徵 shape：train={X_train_feat.shape}  test={X_test_feat.shape}")

        res = run_ml_on_features(X_train_feat, X_test_feat, y,
                                  cfg, train_logger, model_tag=model)

        # ── 輸出提交檔 ──
        submission_dir = cfg.get("OUTPUT", "submission_dir", fallback="submissions")
        os.makedirs(submission_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path  = f"{submission_dir}/feat_{model}_{res['best_clf']}_{timestamp}.csv"
        utils.save_submission(res["best_preds"], label_encoder, test_df, out_path)
        train_logger.info(f"提交檔已輸出：{out_path}")

    train_logger.info("完成！")


if __name__ == "__main__":
    main()