# Whisper 中文语音识别训练项目 - 多数据集版本

基于 OpenAI Whisper 模型在多个中文语音数据集上进行微调的语音识别项目。

## 项目概览

本项目支持多种中文语音数据集的训练，包括：
- AISHELL-1
- Common Voice Chinese
- THCHS-30
- GigaSpeech

## 支持的数据集

| 数据集 | 大小 | 时长 | 语言 |
|--------|------|------|------|
| AISHELL-1 | 141K utterances | 178h | 普通话 |
| Common Voice zh-CN | 200K+ utterances | 100+h | 普通话 |
| THCHS-30 | 30h | 30h | 普通话 |
| GigaSpeech | 10K+ utterances (XS) | 10h+ | 普通话 |

## 目录结构

```
.
├── configs/                  # 配置文件
│   ├── aishell_config.json
│   ├── common_voice_config.json
│   └── thchs30_config.json
├── data/                     # 数据集目录（不上传）
├── models/                   # 模型保存目录
├── results/                  # 训练结果目录
├── docs/                     # 文档目录
├── .env                      # 环境配置
├── .gitignore                # Git忽略文件
├── requirements.txt          # 依赖列表
├── train_common_voice.py     # Common Voice训练脚本
├── train_multiple_datasets.py # 多数据集训练脚本
├── data_config.json          # 数据集配置
└── README.md                 # 项目说明
```

## 环境配置

### 使用 pip 清华镜像（国内用户推荐）

```bash
# 永久配置 pip 镜像源，加速后续所有包下载
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple

# 或临时使用：
# pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 安装依赖

```bash
pip install -r requirements.txt
```

### 环境变量

```env
HF_ENDPOINT=https://hf-mirror.com
HF_HOME=/path/to/hf_cache
```

## 数据集下载配置

### AISHELL-1
```bash
# 下载地址：http://www.aishelltech.com/aishell_1
# 解压到 data/aishell/
```

### Common Voice Chinese
```bash
python -c "from datasets import load_dataset; load_dataset('common_voice', 'zh-CN')"
```

### THCHS-30
```bash
# 下载地址：http://www.openslr.org/18/
# 解压到 data/thchs30/
```

## 训练脚本

### 单数据集训练
```bash
python train_common_voice.py --dataset common_voice
python train_common_voice.py --dataset aishell
```

### 验证训练
```bash
python train_common_voice.py --verify
```

### 全量训练
```bash
python train_common_voice.py
```

## 训练参数

| 参数 | 值 |
|------|-----|
| 模型 | openai/whisper-small |
| 批量大小 | 4 |
| 梯度累积 | 4 |
| 学习率 | 1e-4 |
| 训练步数 | 3000 |
| 预热步数 | 300 |

## 训练结果示例

### AISHELL-1 数据集
| 指标 | 数值 |
|------|------|
| WER | 15.59% |
| CER | 7.12% |
| 词准确率 | 84.40% |
| 字符准确率 | 92.88% |

## 训练遇到的问题

1. **数据集下载失败**：由于网络限制，某些数据集可能无法直接下载
   - 解决方案：使用本地数据集或通过镜像站点下载

2. **内存不足**：处理大规模数据集时可能出现OOM
   - 解决方案：使用流式加载、减小批量大小、梯度累积

3. **数据集格式不统一**：不同数据集的字段名和格式不同
   - 解决方案：统一数据预处理接口

## 结果分析

### WER/CER 分析
- **同音词混淆**：中文存在大量同音词，影响识别准确率
- **口音差异**：不同地区口音会影响模型泛化能力
- **数据质量**：众包数据集质量参差不齐

### 改进建议
- 数据增强（噪声注入、语速变化）
- 多数据集联合训练
- 模型集成

## 相关论文

1. Whisper: Robust Speech Recognition via Large-Scale Weak Supervision
2. AISHELL-1: An Open-Source Mandarin Speech Corpus
3. Common Voice: A Massively-Multilingual Speech Corpus

## 使用文档

### 模型推理
```python
from transformers import WhisperProcessor, WhisperForConditionalGeneration

processor = WhisperProcessor.from_pretrained("openai/whisper-small")
model = WhisperForConditionalGeneration.from_pretrained("./models/final")

# 推理代码...
```

## 许可证

MIT License

## 致谢

- OpenAI Whisper
- Hugging Face Transformers
- 各数据集提供者
