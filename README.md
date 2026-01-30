# ASTRA

**A**ggregated **S**mall **T**ransformer for time se**R**ies cl**A**ssification

基于小型 Transformer 聚合头的时间序列分类器，用于验证预训练 LLM 是否必要。

## 安装

```bash
pip install -r requirements.txt
```

## 使用方法

```bash
# 训练 (medium 配置，推荐)
python scripts/train_ucr_classification.py \
    --dataset Adiac \
    --aggregator_config medium \
    --epochs 50 \
    --batch_size 16 \
    --lr 3e-4

# 自定义配置
python scripts/train_ucr_classification.py \
    --dataset Adiac \
    --num_layers 4 \
    --hidden_size 512 \
    --epochs 50
```

## 模型架构

```
原始时间序列
     ↓
[TSLANet Encoder] → Patch Embeddings
     ↓
[MLP Projector] → 维度对齐
     ↓
[拼接 ANS Token]
     ↓
[Small Transformer Aggregator] → Self-Attention 聚合
     ↓
[提取 ANS 隐状态]
     ↓
[Linear 分类头] → 类别预测
```

## 配置选项

| 配置 | 层数 | Hidden Size | 参数量 |
|------|------|-------------|--------|
| small | 2 | 512 | ~6M |
| medium | 3 | 768 | ~14M |
| large | 4 | 1024 | ~32M |

## 许可证

MIT License