"""
交互式测试终端：加载已训练的 BERT 诈骗检测模型，逐条判断用户输入的消息

用法：
    python interact.py
    python interact.py --model_dir saved_model
    python interact.py --model_dir saved_model --top_k 3
"""

import argparse
import json
import os
import sys

# Windows 终端 UTF-8 输出
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stdin  = io.TextIOWrapper(sys.stdin.buffer,  encoding="utf-8", errors="replace")

import torch
from transformers import BertForSequenceClassification, BertTokenizer

RESET  = "\033[0m"
GREEN  = "\033[92m"
RED    = "\033[91m"
BOLD   = "\033[1m"

DEFAULT_CLASSES = [
    "正常", "赌博博彩", "招嫖色情", "办假证", "虚假办卡",
    "违禁药品", "违规提现", "虚假证明", "虚假手机卡", "地下黑贷", "新类型",
]


def load_model(model_dir: str, device: torch.device):
    print(f"加载模型: {model_dir} ...")
    tokenizer = BertTokenizer.from_pretrained(model_dir)
    model = BertForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()

    # 加载类别名称（训练时保存的 classes.json）
    classes_file = os.path.join(model_dir, "classes.json")
    if os.path.exists(classes_file):
        with open(classes_file, encoding="utf-8") as f:
            class_names = json.load(f)
    else:
        class_names = DEFAULT_CLASSES[: model.config.num_labels]

    print(f"类别数: {len(class_names)}\n")
    return tokenizer, model, class_names


def predict(text: str, tokenizer, model, device, max_len: int):
    enc = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=1)[0].cpu().tolist()
    label_id = int(max(range(len(probs)), key=lambda i: probs[i]))
    return label_id, probs


def colorize(label_id: int, text: str) -> str:
    return (GREEN if label_id == 0 else RED) + text + RESET


def run_interactive(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model, class_names = load_model(args.model_dir, device)

    banner = (
        f"{BOLD}╔══════════════════════════════════════════════════╗\n"
        f"║   BERT ChiFraud 诈骗消息检测 — 交互式测试终端   ║\n"
        f"║   输入消息内容，回车确认；输入 quit 退出         ║\n"
        f"╚══════════════════════════════════════════════════╝{RESET}"
    )
    print(banner)

    while True:
        try:
            user_input = input(f"\n{BOLD}请输入消息>{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            sys.exit(0)

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "q", "退出"}:
            print("再见！")
            sys.exit(0)

        label_id, probs = predict(user_input, tokenizer, model, device, args.max_len)
        label_name = class_names[label_id] if label_id < len(class_names) else str(label_id)
        confidence = probs[label_id] * 100
        is_fraud = label_id != 0

        # 主结果行
        icon = "✗" if is_fraud else "✓"
        main_line = f"[{label_name} {icon}]  置信度: {confidence:.1f}%"
        print(colorize(label_id, main_line))

        # Top-k 候选
        if args.top_k > 1:
            top_indices = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[: args.top_k]
            detail_parts = []
            for i in top_indices:
                name = class_names[i] if i < len(class_names) else str(i)
                color = GREEN if i == 0 else (RED if probs[i] > 0.1 else "")
                detail_parts.append(f"{color}{name}: {probs[i]*100:.1f}%{RESET if color else ''}")
            print("  " + "  |  ".join(detail_parts))


def parse_args():
    parser = argparse.ArgumentParser(description="BERT ChiFraud 诈骗消息检测 — 交互式终端")
    parser.add_argument("--model_dir", default="saved_model", help="已保存模型的目录")
    parser.add_argument("--max_len",   type=int, default=128,  help="最大序列长度（需与训练时一致）")
    parser.add_argument("--top_k",     type=int, default=3,    help="显示概率最高的 k 个类别")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if not os.path.exists(args.model_dir):
        print(f"错误：模型目录 '{args.model_dir}' 不存在，请先运行 train.py 训练模型。")
        sys.exit(1)

    run_interactive(args)
