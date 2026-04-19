"""
训练脚本：基于 bert-base-chinese 微调 ChiFraud 诈骗消息 11 分类模型
参考：https://github.com/xuemingxxx/ChiFraud

数据集格式（Tab 分隔）：
    Label_id\tText
    0\t正常消息...
    1\t赌博相关文本...

标签说明（来自 ChiFraud class.txt）：
    0=正常  1=赌博博彩  2=招嫖色情  3=办假证  4=虚假办卡
    5=违禁药品  6=违规提现  7=虚假证明  8=虚假手机卡  9=地下黑贷  10=新类型

用法示例：
    # 使用 ChiFraud 数据集（默认路径 ../ChiFraud/dataset）
    python train.py

    # 指定数据目录与超参数
    python train.py --data_dir ../ChiFraud/dataset --epochs 5 --batch_size 32

    # 使用自定义 TSV 数据（列名 Label_id / Text，Tab 分隔）
    python train.py --train_path data/train.tsv --dev_path data/dev.tsv
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import transformers
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_class_weight
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import BertForSequenceClassification, BertTokenizer, get_linear_schedule_with_warmup

# 屏蔽 transformers 5.x 加载时的 LOAD REPORT 详细输出
transformers.logging.set_verbosity_error()

# ChiFraud 11 类标签（与 class.txt 对应）
CHIFRAUD_CLASSES = [
    "正常", "赌博博彩", "招嫖色情", "办假证", "虚假办卡",
    "违禁药品", "违规提现", "虚假证明", "虚假手机卡", "地下黑贷", "新类型",
]


# ── 工具函数 ─────────────────────────────────────────────────────────────────

def load_class_names(class_file: str) -> list[str]:
    """从 ChiFraud class.txt 读取类别名称，格式：'0 正常'"""
    if not os.path.exists(class_file):
        return CHIFRAUD_CLASSES
    names = {}
    with open(class_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) == 2:
                names[int(parts[0])] = parts[1]
    return [names.get(i, str(i)) for i in range(max(names) + 1)]


def load_tsv(path: str, max_samples: int = None) -> tuple[list[str], list[int]]:
    """
    加载 ChiFraud 格式的 TSV 文件（Label_id\tText，含表头）。
    返回 (texts, labels)。
    """
    df = pd.read_csv(path, sep="\t", on_bad_lines="skip", dtype={"Label_id": int, "Text": str})
    df = df.dropna(subset=["Label_id", "Text"])
    if max_samples:
        df = df.sample(n=min(max_samples, len(df)), random_state=42)
    return df["Text"].tolist(), df["Label_id"].tolist()


# ── 数据集 ────────────────────────────────────────────────────────────────────

class FraudDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_len: int):
        self.labels = torch.tensor(labels, dtype=torch.long)
        # 逐条 tokenize 以节省内存（避免对超大数据集一次性批量编码）
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_len,
            return_tensors="pt",
        )

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "token_type_ids": self.encodings["token_type_ids"][idx],
            "labels":         self.labels[idx],
        }


# ── 评估函数 ──────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader, device, loss_fct=None) -> tuple[float, float]:
    """返回 (avg_loss, accuracy)"""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        if loss_fct is not None:
            loss = loss_fct(outputs.logits, batch["labels"])
        else:
            loss = outputs.loss
        total_loss += loss.item()
        preds = torch.argmax(outputs.logits, dim=1)
        correct += (preds == batch["labels"]).sum().item()
        total += len(batch["labels"])
    model.train()
    return total_loss / len(loader), correct / total


# ── 训练主函数 ────────────────────────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # ── 加载类别名称
    class_file = os.path.join(args.data_dir, "class.txt") if args.data_dir else ""
    class_names = load_class_names(class_file)
    num_labels = len(class_names)
    print(f"类别数: {num_labels}  {class_names}")

    # ── 确定数据路径
    def resolve(explicit, data_dir, filename):
        if explicit:
            return explicit
        if data_dir:
            return os.path.join(data_dir, filename)
        return None

    train_path = resolve(args.train_path, args.data_dir, "ChiFraud_train.csv")
    dev_path   = resolve(args.dev_path,   args.data_dir, "ChiFraud_t2022.csv")
    test_path  = resolve(args.test_path,  args.data_dir, "ChiFraud_t2023.csv")

    for label, path in [("训练集", train_path), ("验证集", dev_path)]:
        if not path or not os.path.exists(path):
            raise FileNotFoundError(f"{label}文件不存在: {path}\n"
                                    "请用 --data_dir 指向 ChiFraud/dataset 目录，或用 --train_path / --dev_path 手动指定。")

    print(f"加载数据...")
    train_texts, train_labels = load_tsv(train_path, args.max_train_samples)
    dev_texts,   dev_labels   = load_tsv(dev_path,   args.max_dev_samples)
    print(f"  训练集: {len(train_texts):,} 条")
    print(f"  验证集: {len(dev_texts):,} 条")

    # ── 计算类别权重（解决类别不平衡问题，class 0=正常占 86.7%）
    classes_array = np.array(sorted(set(train_labels)))
    weights = compute_class_weight("balanced", classes=classes_array, y=train_labels)
    # 补全到 num_labels 个权重（若某类在训练集中缺失则权重为 1.0）
    class_weights = torch.ones(num_labels)
    for i, cls in enumerate(classes_array):
        class_weights[cls] = weights[i]
    class_weights = class_weights.to(device)
    print(f"  类别权重: { {class_names[i]: round(float(class_weights[i]),2) for i in range(num_labels)} }")
    loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights)

    # ── 加载 tokenizer & 模型
    print(f"\n加载模型: {args.model_name}")
    tokenizer = BertTokenizer.from_pretrained(args.model_name)
    model = BertForSequenceClassification.from_pretrained(args.model_name, num_labels=num_labels)
    model.to(device)

    train_loader = DataLoader(
        FraudDataset(train_texts, train_labels, tokenizer, args.max_len),
        batch_size=args.batch_size, shuffle=True, num_workers=0,
    )
    dev_loader = DataLoader(
        FraudDataset(dev_texts, dev_labels, tokenizer, args.max_len),
        batch_size=args.batch_size * 2,
    )

    # ── 优化器 & 调度器（参考 ChiFraud：Adam + warmup）
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=total_steps // 10,
        num_training_steps=total_steps,
    )

    best_dev_loss = float("inf")
    no_improve_steps = 0
    global_step = 0
    log_every = max(1, len(train_loader) // 5)  # 每 epoch 打印 5 次进度

    print(f"\n开始训练  epochs={args.epochs}  batch={args.batch_size}  lr={args.lr}  early_stop={args.patience} steps\n")

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")

        for step, batch in enumerate(pbar, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = loss_fct(outputs.logits, batch["labels"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            epoch_loss += loss.item()
            global_step += 1

            # 定期在验证集上评估（参考 ChiFraud 的 require_improvement 机制）
            if global_step % args.eval_steps == 0:
                dev_loss, dev_acc = evaluate(model, dev_loader, device, loss_fct)
                pbar.write(f"  step {global_step:>6}  train_loss={epoch_loss/step:.4f}"
                           f"  dev_loss={dev_loss:.4f}  dev_acc={dev_acc:.4f}", end="")

                if dev_loss < best_dev_loss:
                    best_dev_loss = dev_loss
                    no_improve_steps = 0
                    os.makedirs(args.output_dir, exist_ok=True)
                    model.save_pretrained(args.output_dir)
                    tokenizer.save_pretrained(args.output_dir)
                    # 保存类别名称供 interact.py 使用
                    with open(os.path.join(args.output_dir, "classes.json"), "w", encoding="utf-8") as f:
                        json.dump(class_names, f, ensure_ascii=False)
                    pbar.write("  ✓ 已保存最优模型")
                else:
                    no_improve_steps += args.eval_steps
                    pbar.write(f"  (已 {no_improve_steps} steps 无提升)")
                    if no_improve_steps >= args.patience:
                        pbar.write(f"\n验证集 {no_improve_steps} steps 无改善，提前停止训练。")
                        break
        else:
            continue
        break  # 内层 break 触发外层 break

    # ── 最终测试集评估
    if test_path and os.path.exists(test_path):
        print(f"\n加载测试集: {test_path}")
        test_texts, test_labels = load_tsv(test_path, args.max_dev_samples)
        test_loader = DataLoader(
            FraudDataset(test_texts, test_labels, tokenizer, args.max_len),
            batch_size=args.batch_size * 2,
        )
        # 加载最优模型评估
        best_model = BertForSequenceClassification.from_pretrained(args.output_dir, num_labels=num_labels)
        best_model.to(device)
        best_model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="测试集评估"):
                batch = {k: v.to(device) for k, v in batch.items()}
                preds = torch.argmax(best_model(**batch).logits, dim=1)
                all_preds.extend(preds.cpu().tolist())
                all_true.extend(batch["labels"].cpu().tolist())

        present_labels = sorted(set(all_true) | set(all_preds))
        target_names = [class_names[i] for i in present_labels if i < len(class_names)]
        print("\n── 测试集分类报告 (ChiFraud_t2023) ────────────────")
        print(classification_report(all_true, all_preds,
                                    labels=present_labels, target_names=target_names, digits=4))

    print(f"\n训练完成。最优模型保存在: {args.output_dir}")
    print(f"启动交互测试：uv run python interact.py --model_dir {args.output_dir}")


# ── 参数解析 ──────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="BERT ChiFraud 诈骗消息分类训练脚本")
    # 数据
    grp = parser.add_argument_group("数据")
    grp.add_argument("--data_dir",         default="dataset",
                     help="数据集目录（含 ChiFraud_train.csv / t2022 / t2023 / class.txt）")
    grp.add_argument("--train_path",       default=None, help="自定义训练集 TSV（覆盖 --data_dir）")
    grp.add_argument("--dev_path",         default=None, help="自定义验证集 TSV（覆盖 --data_dir）")
    grp.add_argument("--test_path",        default=None, help="自定义测试集 TSV（覆盖 --data_dir）")
    grp.add_argument("--max_train_samples",type=int, default=None, help="限制训练样本数（调试用）")
    grp.add_argument("--max_dev_samples",  type=int, default=None, help="限制验证/测试样本数")
    # 模型
    grp2 = parser.add_argument_group("模型")
    grp2.add_argument("--model_name",  default="bert-base-chinese", help="预训练模型名称或本地路径")
    grp2.add_argument("--output_dir",  default="saved_model",       help="模型保存目录")
    grp2.add_argument("--max_len",     type=int,   default=128,     help="最大 token 长度")
    # 训练
    grp3 = parser.add_argument_group("训练")
    grp3.add_argument("--epochs",      type=int,   default=3,       help="训练轮数")
    grp3.add_argument("--batch_size",  type=int,   default=16,      help="批大小")
    grp3.add_argument("--lr",          type=float, default=2e-5,    help="学习率")
    grp3.add_argument("--eval_steps",  type=int,   default=500,     help="每隔多少 step 在验证集评估一次")
    grp3.add_argument("--patience",    type=int,   default=2000,    help="early stopping：验证集无提升的最大 step 数")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
