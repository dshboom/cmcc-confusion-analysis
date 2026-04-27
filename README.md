# CMCC 意图分类评估与混淆分析

该项目提供一个用于评估 `CMCC` 意图分类模型的脚本 `main.py`。脚本会加载基础分类模型和 `LoRA checkpoint`，对数据集执行预测，并输出整体指标、类别级性能和混淆分析结果。

## 功能说明

- 评估模型在数据集上的整体准确率
- 统计每个类别的 `accuracy / precision / recall / f1`
- 分析每个真实类别最容易被误判成哪些类别
- 收集误分类样本和高置信度错误样本
- 将分析结果保存为 `JSON` 文件，便于后续排查和可视化

## 目录说明

- `main.py`：评估与混淆分析主脚本
- `merged_all.json`：示例数据文件
- `*.json`：历史分析结果输出文件

## 运行环境

建议使用 Python 3.10 及以上版本。

安装依赖：

```bash
pip install torch transformers peft numpy tqdm
```

## 输入数据要求

脚本接收的是数据目录 `--data_path`，不是单个数据文件路径。

程序会按以下顺序查找数据文件：

1. `merged_all.json`
2. `train_new.json`

支持两种数据格式：

1. 一个完整的 JSON 数组
2. 每行一条 JSON 的 JSONL 格式

每条样本至少包含以下字段：

```json
{
  "word_mf2": "用户文本内容",
  "c_numerical": 3,
  "sentence_sep": "句子1[SEP]句子2",
  "label_raw": "原始标签名"
}
```

字段说明：

- `word_mf2`：模型输入文本
- `c_numerical`：真实类别编号
- `sentence_sep`：可选，用于统计对话轮次
- `label_raw`：可选，原始标签名称

## 使用方式

基础命令：

```bash
python main.py --model_path "D:\models\cmcc-base-model" --lora_checkpoint "D:\models\cmcc-lora\checkpoint-12800" --data_path "D:\data\cmcc" --output_file "confusion_analysis_enhanced.json"
```

## 参数说明

| 参数 | 说明 | 默认值 |
| --- | --- | --- |
| `--model_path` | 基础模型路径 | `~/SFTM/model` |
| `--lora_checkpoint` | LoRA checkpoint 路径 | 代码内默认路径 |
| `--data_path` | 数据目录路径 | `~/SFTM/data` |
| `--max_len` | 最大序列长度 | `512` |
| `--num_labels` | 类别数量 | `34` |
| `--batch_size` | 批处理大小 | `8` |
| `--top_k` | 每个真实类别展示前 k 个最易混淆类别 | `3` |
| `--num_samples` | 每个混淆类别显示的样本数 | `2` |
| `--show_samples` | 是否在控制台打印混淆样本 | 关闭 |
| `--save_full_text` | 是否在输出 JSON 中保存完整文本 | 关闭 |
| `--output_file` | 输出结果文件路径 | `confusion_analysis_enhanced.json` |

## 使用示例

### 1. 基础评估

```bash
python main.py --model_path "D:\models\cmcc-base-model" --lora_checkpoint "D:\models\cmcc-lora\checkpoint-12800" --data_path "D:\data\cmcc" --output_file "result.json"
```

### 2. 显示混淆样本

```bash
python main.py --model_path "D:\models\cmcc-base-model" --lora_checkpoint "D:\models\cmcc-lora\checkpoint-12800" --data_path "D:\data\cmcc" --top_k 5 --num_samples 3 --show_samples --output_file "confusion_with_samples.json"
```

### 3. 保存完整文本

```bash
python main.py --model_path "D:\models\cmcc-base-model" --lora_checkpoint "D:\models\cmcc-lora\checkpoint-12800" --data_path "D:\data\cmcc" --save_full_text --output_file "confusion_full_text.json"
```

### 4. 调整批大小和最大长度

```bash
python main.py --model_path "D:\models\cmcc-base-model" --lora_checkpoint "D:\models\cmcc-lora\checkpoint-12800" --data_path "D:\data\cmcc" --batch_size 16 --max_len 256 --num_labels 34
```

## 输出结果说明

运行完成后，脚本会在控制台输出：

- 整体准确率
- 总误分类样本数
- 高置信度错误数
- 每个类别最容易混淆到的目标类别

同时生成一个 `JSON` 文件，主要包含以下字段：

- `summary`：整体统计信息
- `config`：本次运行配置
- `class_performance`：每个类别的性能指标
- `worst_performing_classes`：表现最差的类别
- `best_performing_classes`：表现最好的类别
- `confusion_matrix`：混淆矩阵
- `confusion_analysis`：最容易混淆的类别分析
- `misclassified_samples`：误分类样本
- `high_confidence_errors`：高置信度错误样本

### 输出 JSON 示例

下面是一个简化后的输出示例，字段结构与脚本实际生成结果一致：

```json
{
  "summary": {
    "total_samples": 3200,
    "accuracy": 0.5619,
    "correct_predictions": 1798,
    "wrong_predictions": 1402,
    "high_confidence_errors": 948,
    "total_classes": 33,
    "evaluation_time": "2026-04-19 00:47:51"
  },
  "config": {
    "model_path": "/root/SFTM/model",
    "lora_checkpoint": "/root/SFTM/intent-detection_uni/ckpt/cmcc-qwen/checkpoint-12800",
    "data_file": "/root/SFTM/data/dev_new.json",
    "batch_size": 16,
    "max_len": 800,
    "top_k": 5,
    "num_labels": 34
  },
  "class_performance": {
    "0": {
      "total_samples": 507,
      "correct": 259,
      "wrong": 248,
      "accuracy": 0.5108,
      "precision": 0.5159,
      "recall": 0.5108,
      "f1_score": 0.5134,
      "avg_text_length": 401.3,
      "most_confused_with": [
        {
          "class": 2,
          "count": 45,
          "percentage": 8.88
        },
        {
          "class": 4,
          "count": 36,
          "percentage": 7.1
        }
      ]
    }
  },
  "worst_performing_classes": [
    {
      "class": "24",
      "f1": 0.1023,
      "accuracy": 0.125
    }
  ],
  "best_performing_classes": [
    {
      "class": "11",
      "f1": 0.9521,
      "accuracy": 0.9487
    }
  ],
  "confusion_matrix": {
    "0": {
      "0": 259,
      "2": 45,
      "4": 36,
      "6": 34
    }
  },
  "confusion_analysis": {
    "0": {
      "2": {
        "count": 45,
        "percentage": 8.88,
        "avg_confidence": 0.8234,
        "samples": [
          {
            "index": 12,
            "true_label": 0,
            "pred_label": 2,
            "confidence": 0.9132,
            "text_preview": "用户咨询套餐办理相关内容......",
            "text_length": 386,
            "dialogue_turns": 4,
            "label_raw": "套餐咨询"
          }
        ]
      }
    }
  },
  "misclassified_samples": [
    {
      "index": 12,
      "true_label": 0,
      "predicted_label": 2,
      "confidence": 0.9132,
      "text_length": 386,
      "dialogue_turns": 4,
      "text_preview": "用户咨询套餐办理相关内容......",
      "full_text": "用户咨询套餐办理相关内容，涉及多个轮次对话......",
      "label_raw": "套餐咨询",
      "sentence_sep_preview": "你好[SEP]我想办理套餐[SEP]请问怎么办理......"
    }
  ],
  "high_confidence_errors": [
    {
      "index": 12,
      "true_label": 0,
      "predicted_label": 2,
      "confidence": 0.9132,
      "text_length": 386,
      "dialogue_turns": 4,
      "text_preview": "用户咨询套餐办理相关内容......",
      "full_text": "用户咨询套餐办理相关内容，涉及多个轮次对话......",
      "label_raw": "套餐咨询",
      "sentence_sep_preview": "你好[SEP]我想办理套餐[SEP]请问怎么办理......"
    }
  ]
}
```

### 字段含义对照表

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `summary.total_samples` | `int` | 总样本数 |
| `summary.accuracy` | `float` | 整体准确率 |
| `summary.correct_predictions` | `int` | 预测正确数量 |
| `summary.wrong_predictions` | `int` | 预测错误数量 |
| `summary.high_confidence_errors` | `int` | 高置信度误分类数量，阈值为 `0.8` |
| `summary.total_classes` | `int` | 数据中实际出现的类别数 |
| `summary.evaluation_time` | `string` | 评估完成时间 |
| `config.model_path` | `string` | 基础模型路径 |
| `config.lora_checkpoint` | `string` | LoRA 权重路径 |
| `config.data_file` | `string` | 实际读取的数据文件路径 |
| `config.batch_size` | `int` | 推理批大小 |
| `config.max_len` | `int` | 最大序列长度 |
| `config.top_k` | `int` | 每个类别保留的前 `k` 个混淆类别 |
| `config.num_labels` | `int` | 模型类别总数 |
| `class_performance.<label>` | `object` | 某个真实类别的统计结果 |
| `class_performance.<label>.total_samples` | `int` | 该类别样本总数 |
| `class_performance.<label>.correct` | `int` | 该类别预测正确数 |
| `class_performance.<label>.wrong` | `int` | 该类别预测错误数 |
| `class_performance.<label>.accuracy` | `float` | 该类别准确率 |
| `class_performance.<label>.precision` | `float` | 该类别精确率 |
| `class_performance.<label>.recall` | `float` | 该类别召回率 |
| `class_performance.<label>.f1_score` | `float` | 该类别 F1 值 |
| `class_performance.<label>.avg_text_length` | `float` | 该类别样本文本平均长度 |
| `class_performance.<label>.most_confused_with` | `array` | 该类别最常被误判到的类别列表 |
| `worst_performing_classes` | `array` | F1 最低的若干类别 |
| `best_performing_classes` | `array` | F1 最高的若干类别 |
| `confusion_matrix` | `object` | 混淆矩阵，外层键是真实类别，内层键是预测类别 |
| `confusion_analysis` | `object` | 每个真实类别的重点混淆分析 |
| `confusion_analysis.<true>.<pred>.count` | `int` | 真实类别 `<true>` 被预测成 `<pred>` 的次数 |
| `confusion_analysis.<true>.<pred>.percentage` | `float` | 该误判占真实类别总数的比例 |
| `confusion_analysis.<true>.<pred>.avg_confidence` | `float` | 该类误判的平均预测置信度 |
| `confusion_analysis.<true>.<pred>.samples` | `array` | 混淆样本示例，仅在 `--show_samples` 时填充 |
| `misclassified_samples` | `array` | 误分类样本明细，默认最多保留 `1000` 条 |
| `high_confidence_errors` | `array` | 高置信度误分类样本，默认最多保留 `100` 条 |

### 样本字段说明

`misclassified_samples` 和 `high_confidence_errors` 中的单条样本通常包含以下字段：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `index` | `int` | 样本在数据集中的索引 |
| `true_label` | `int` | 真实类别编号 |
| `predicted_label` | `int` | 预测类别编号 |
| `confidence` | `float` | 预测置信度 |
| `text_length` | `int` | 文本长度 |
| `dialogue_turns` | `int` | 对话轮次数，基于 `sentence_sep` 中 `[SEP]` 数量估算 |
| `text_preview` | `string` | 文本预览 |
| `full_text` | `string` | 完整文本或截断文本，取决于是否启用 `--save_full_text` |
| `label_raw` | `string` | 原始标签名称 |
| `sentence_sep_preview` | `string` | `sentence_sep` 字段的预览内容 |

### 补充说明

- `class_performance`、`confusion_matrix` 和 `confusion_analysis` 的类别键使用字符串形式，例如 `"0"`、`"1"`。
- `confusion_analysis` 中的 `samples` 最多保留少量示例，用于快速查看典型混淆样本。
- `misclassified_samples` 中的 `full_text` 即使未开启 `--save_full_text`，也会保留截断后的文本内容。
- 如果某个类别没有发生误判，它可能不会出现在对应的 `confusion_analysis` 条目中。

## 注意事项

- 虽然脚本会检测 `cuda` 是否可用，但模型加载时使用了 `device_map='cuda'`，因此实际运行通常需要可用 GPU。
- `--data_path` 必须是目录，且目录中需要存在 `merged_all.json` 或 `train_new.json`。
- `--num_labels` 必须与训练时的类别数保持一致。
- 开启 `--save_full_text` 后，输出文件体积会明显增大。

## 文件示例

如果当前目录结构如下：

```text
uploads/
|- main.py
|- merged_all.json
```

可以直接运行：

```bash
python main.py --model_path "D:\models\cmcc-base-model" --lora_checkpoint "D:\models\cmcc-lora\checkpoint-12800" --data_path "." --output_file "analysis.json"
```
