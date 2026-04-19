# Spam Detector — BERT ChiFraud 诈骗消息检测

基于 `bert-base-chinese` 微调的中文 IM 诈骗消息分类模型，使用 [ChiFraud](https://github.com/xuemingxxx/ChiFraud) 数据集训练。

## 效果

| 指标 | 值 |
|------|-----|
| 验证集准确率（ChiFraud_t2022，96K 条） | **99.02%** |
| 分类类别数 | **11 类** |
| 训练设备 | NVIDIA T4 GPU |

## 11 类标签

| ID | 类别 |
|----|------|
| 0 | 正常 |
| 1 | 赌博博彩 |
| 2 | 招嫖色情 |
| 3 | 办假证 |
| 4 | 虚假办卡 |
| 5 | 违禁药品 |
| 6 | 违规提现 |
| 7 | 虚假证明 |
| 8 | 虚假手机卡 |
| 9 | 地下黑贷 |
| 10 | 新类型 |

## 快速开始

### 环境安装（使用 uv）

```bash
# 安装 uv（如未安装）
pip install uv

# 安装依赖
uv sync
```

### 数据集准备

从 [ChiFraud](https://github.com/xuemingxxx/ChiFraud) 下载数据集，将以下文件放入 `dataset/` 目录：

```
dataset/
├── ChiFraud_train.csv   # 训练集（~192K 条）
├── ChiFraud_t2022.csv   # 验证集（~96K 条）
├── ChiFraud_t2023.csv   # 测试集（~121K 条）
└── class.txt            # 类别名称（已包含）
```

数据格式（Tab 分隔）：

```
Label_id	Text
0	正常消息内容...
1	赌博相关诈骗文本...
```

### 训练

```bash
# 默认参数（3 轮，batch=16，lr=2e-5）
uv run python train.py

# 自定义超参数
uv run python train.py --epochs 5 --batch_size 32 --lr 2e-5

# 在 GPU 服务器上快速训练（推荐）
uv run python train.py --epochs 3 --batch_size 32 --eval_steps 400
```

> **注意：** 完整训练集 192K 条，强烈建议使用 GPU（T4 约需 4 小时/epoch）。CPU 训练极慢。

训练参数说明：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--data_dir` | `dataset` | 数据集目录 |
| `--model_name` | `bert-base-chinese` | 预训练模型名称或本地路径 |
| `--output_dir` | `saved_model` | 模型保存目录 |
| `--epochs` | `3` | 训练轮数 |
| `--batch_size` | `16` | 批大小 |
| `--lr` | `2e-5` | 学习率 |
| `--eval_steps` | `500` | 每隔多少步评估一次 |
| `--patience` | `2000` | early stopping 阈值（步数） |
| `--max_len` | `128` | 最大 token 长度 |

### 交互式测试终端

```bash
uv run python interact.py --model_dir saved_model
```

示例输出：

```
╔══════════════════════════════════════════════════╗
║   BERT ChiFraud 诈骗消息检测 — 交互式测试终端   ║
║   输入消息内容，回车确认；输入 quit 退出         ║
╚══════════════════════════════════════════════════╝

请输入消息> 北京信用卡代还【881-4407-3126】微信同号信用卡垫还蚂蚁花呗取现
[违规提现 ✗]  置信度: 100.0%
  违规提现: 100.0%  |  虚假办卡: 0.0%  |  虚假手机卡: 0.0%

请输入消息> 明天开会记得准时，会议室B203
[正常 ✓]  置信度: 99.9%
  正常: 99.9%  |  虚假证明: 0.0%  |  赌博博彩: 0.0%
```

### REST API 服务

```bash
uv run uvicorn api:app --host 127.0.0.1 --port 54321
```

接口：

```
GET  /         # Web Demo 页面
GET  /health   # 健康检查
POST /predict  # 文本分类

# 示例
curl -X POST http://127.0.0.1:54321/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "奇趣分分彩出号有没有规律，导师回血QQ：4471188", "top_k": 3}'
```

响应示例：

```json
{
  "label_id": 1,
  "label": "赌博博彩",
  "confidence": 0.999,
  "elapsed_ms": 45.2,
  "top_k": [
    {"label_id": 1, "label": "赌博博彩", "score": 0.999},
    {"label_id": 9, "label": "地下黑贷", "score": 0.001},
    {"label_id": 0, "label": "正常",     "score": 0.000}
  ]
}
```

### Docker

```bash
docker build -t spam-detector .
docker run -p 54321:54321 -v $(pwd)/saved_model:/app/saved_model spam-detector
```

## 项目结构

```
spam-detector/
├── train.py          # 训练脚本（ChiFraud 11 分类，含类别权重）
├── interact.py       # 交互式测试终端
├── api.py            # FastAPI REST API
├── dataset/
│   └── class.txt     # 类别名称映射
├── saved_model/      # 训练后的模型（model.safetensors 不含于仓库）
│   ├── config.json
│   ├── classes.json
│   ├── tokenizer.json
│   └── tokenizer_config.json
├── static/
│   └── demo.html     # Web Demo 前端
├── pyproject.toml    # uv 依赖配置
└── Dockerfile
```

## 技术细节

- **基础模型：** `bert-base-chinese`（12层 Transformer，110M 参数）
- **类别不平衡处理：** 使用 `sklearn.compute_class_weight("balanced")` 计算加权损失，`CrossEntropyLoss(weight=...)`
  - `正常` 类占训练集 86.7%，权重约 0.12
  - `办假证` 等稀有类权重高达 36~40
- **优化器：** AdamW，学习率线性衰减，warmup 10%
- **Early stopping：** 验证集损失 2000 步无改善则停止

## 数据来源

ChiFraud 数据集来自论文：

> Xue, M., et al. "ChiFraud: A Cross-Domain Fraud Detection Dataset for Chinese IM Messages." (2023)
> https://github.com/xuemingxxx/ChiFraud
