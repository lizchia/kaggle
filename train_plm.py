import os
os.environ["CUDA_VISIBLE_DEVICES"] = "4"
import sys
import time
import argparse
import traceback
import numpy as np
import pandas as pd
from datetime import datetime

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoTokenizer,
                          AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup)
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight

import utils

# ═══════════════════════════════════════════════
#  1. Dataset 定義
# ═══════════════════════════════════════════════

class MedicalTextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.encodings = tokenizer(texts, truncation=True, padding="max_length", 
                                   max_length=max_length, return_tensors="pt")
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self): return len(self.labels)
    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = self.labels[idx]
        return item

class MedicalTextDatasetInfer(Dataset):
    def __init__(self, texts, tokenizer, max_length):
        self.encodings = tokenizer(texts, truncation=True, padding="max_length", 
                                   max_length=max_length, return_tensors="pt")

    def __len__(self): return self.encodings["input_ids"].shape[0]
    def __getitem__(self, idx):
        return {key: val[idx] for key, val in self.encodings.items()}

# ═══════════════════════════════════════════════
#  2. 訓練與驗證邏輯
# ═══════════════════════════════════════════════

def train_epoch(model, loader, optimizer, scheduler, device, class_weights=None):
    model.train()
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    total_loss, all_preds, all_labels = 0.0, [], []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attn_mask = batch["attention_mask"].to(device)
        labels    = batch["labels"].to(device)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attn_mask)
        loss    = criterion(outputs.logits, labels)
        
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        all_preds.extend(outputs.logits.argmax(dim=-1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return {"loss": total_loss/len(loader), "acc": accuracy_score(all_labels, all_preds), "f1": f1_score(all_labels, all_preds, average="macro")}

@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    for batch in loader:
        input_ids, attn_mask, labels = batch["input_ids"].to(device), batch["attention_mask"].to(device), batch["labels"].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
        total_loss += outputs.loss.item()
        preds = outputs.logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds); all_labels.extend(labels.cpu().numpy())

    return {"loss": total_loss/len(loader), "acc": accuracy_score(all_labels, all_preds), "f1_macro": f1_score(all_labels, all_preds, average="macro"), "preds": np.array(all_preds), "labels": np.array(all_labels)}

# ═══════════════════════════════════════════════
#  3. K-fold Fine-tune 主迴圈
# ═══════════════════════════════════════════════

def run_kfold_finetune(model_name_hf, texts, y, cfg, device, train_logger, label_encoder, only_fold=-1):
    max_length = cfg.getint("PLM", "max_length", fallback=256)
    epochs     = cfg.getint("PLM", "epochs", fallback=3)
    batch_size = cfg.getint("PLM", "batch_size", fallback=16)
    lr         = cfg.getfloat("PLM", "learning_rate", fallback=2e-5)
    
    weights = compute_class_weight('balanced', classes=np.unique(y), y=y)
    class_weights = torch.tensor(weights, dtype=torch.float).to(device)
    train_logger.info(f"Class Weights applied: {weights}")

    skf = StratifiedKFold(n_splits=cfg.getint("VALIDATION", "k_folds", fallback=5), shuffle=True, random_state=42)
    tokenizer = AutoTokenizer.from_pretrained(model_name_hf)
    fold_metrics, best_val_f1, best_fold = [], -1, -1
    save_dir = os.path.join(cfg.get("PLM", "biobert_save_path", fallback="saved_models/plm"), "kfold")
    os.makedirs(save_dir, exist_ok=True)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(texts, y), start=1):
        if only_fold != -1 and fold_idx != only_fold: continue
        train_logger.info(f"\n--- Fold {fold_idx} ---")
        
        train_dl = DataLoader(MedicalTextDataset([texts[i] for i in train_idx], y[train_idx], tokenizer, max_length), batch_size=batch_size, shuffle=True)
        val_dl   = DataLoader(MedicalTextDataset([texts[i] for i in val_idx], y[val_idx], tokenizer, max_length), batch_size=batch_size)

        model = AutoModelForSequenceClassification.from_pretrained(model_name_hf, num_labels=len(weights)).to(device)
        optimizer = AdamW(model.parameters(), lr=lr)
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=len(train_dl)*epochs)

        best_fold_f1, b_preds, b_labels = -1, None, None
        for epoch in range(1, epochs + 1):
            train_met = train_epoch(model, train_dl, optimizer, scheduler, device, class_weights)
            val_met   = eval_epoch(model, val_dl, device)
            train_logger.info(f"Ep {epoch} | Val F1: {val_met['f1_macro']:.4f}")
            if val_met["f1_macro"] > best_fold_f1:
                best_fold_f1, b_preds, b_labels = val_met["f1_macro"], val_met["preds"], val_met["labels"]
                model.save_pretrained(os.path.join(save_dir, f"fold{fold_idx}_best"))
                tokenizer.save_pretrained(os.path.join(save_dir, f"fold{fold_idx}_best"))

        train_logger.info(f"\n[Fold {fold_idx} Report]\n{classification_report(b_labels, b_preds, target_names=label_encoder.classes_)}")
        fold_metrics.append(best_fold_f1)
        if best_fold_f1 > best_val_f1: best_val_f1, best_fold = best_fold_f1, fold_idx
        del model; torch.cuda.empty_cache()

    return {"best_ckpt_path": os.path.join(save_dir, f"fold{best_fold}_best"), "mean_f1": np.mean(fold_metrics)}

# ═══════════════════════════════════════════════
#  4. 主流程 (含推論與輸出)
# ═══════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--config", default="project.conf"); parser.add_argument("--fold", default=-1, type=int); args = parser.parse_args()
    cfg = utils.load_config(args.config); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Logger 初始化 (簡化版)
    import logging; logging.basicConfig(level=logging.INFO); train_logger = logging.getLogger("PLM")

    # 載入資料
    train_df, test_df = utils.load_data(cfg)
    y, label_encoder = utils.encode_labels(train_df["label"])
    train_texts = train_df["condition"].fillna("").tolist()
    test_texts  = test_df["condition"].fillna("").tolist()

    # 模型訓練
    model_name = cfg.get("PLM", "gatortron", fallback="UFNLP/gatortron-base")
    results = run_kfold_finetune(model_name, train_texts, y, cfg, device, train_logger, label_encoder, args.fold)

    # ════ 推論階段 ════
    train_logger.info(f"Loading best model from {results['best_ckpt_path']} for inference...")
    tokenizer = AutoTokenizer.from_pretrained(results["best_ckpt_path"])
    model = AutoModelForSequenceClassification.from_pretrained(results["best_ckpt_path"]).to(device)
    
    test_dl = DataLoader(MedicalTextDatasetInfer(test_texts, tokenizer, cfg.getint("PLM", "max_length", fallback=256)), 
                         batch_size=cfg.getint("PLM", "batch_size", fallback=16))

    model.eval(); all_preds = []
    with torch.no_grad():
        for batch in test_dl:
            logits = model(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits
            all_preds.extend(logits.argmax(dim=-1).cpu().numpy())

    # ════ 輸出 Kaggle 提交檔 ════
    submission_dir = cfg.get("OUTPUT", "submission_dir", fallback="submissions")
    os.makedirs(submission_dir, exist_ok=True)
    out_path = f"{submission_dir}/plm_biobert_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    
    # 這裡呼叫你的 utils.save_submission，確保它能處理數字轉字串
    utils.save_submission(np.array(all_preds), label_encoder, test_df, out_path)
    train_logger.info(f"Submission saved to: {out_path}")

if __name__ == "__main__":
    main()