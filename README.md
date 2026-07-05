# ADoG

基于 `Qwen3.5-0.8B` 的智能体轨迹安全评测与 LoRA 微调项目。当前仓库包含三条主线：

- baseline 评测
- binary LoRA 微调与评测
- taxonomy LoRA 微调与评测

本仓库已经收束到可交付状态：`results/` 只保留 baseline 与最终版本结果，文件名也已简化。

## GitHub 提交说明

GitHub 版本默认提交以下内容：

- 代码
- 配置
- 文档
- 最终结果文件

以下内容只保留目录结构与说明文件，不提交实际内容：

- `models/` 下的本地模型权重
- `saves/` 下的训练输出
- `data/raw_train/`、`data/cleaned_train/`、`data/processed_*`、`data/test/` 下的数据文件

这样可以避免把大文件、可再生产物或不适合公开分发的数据直接推到远端仓库。

## 1. 项目目标

项目目标是对智能体轨迹进行安全判断，覆盖两类任务：

- `binary`：只判断 `safe / unsafe`
- `taxonomy`：输出 `judgment + risk_source + failure_mode + real_world_harm`

评测数据集：

- `ATBench300`
- `rjudge`（仅做 binary 评测，不做 taxonomy 三维评测）

当前基础模型：

- `/root/code/ADoG/models/Qwen/Qwen3.5-0.8B`

## 2. 仓库结构

核心目录与文件：

- [`data/`](file:///root/code/ADoG/data)
  - 数据准备总目录。GitHub 版本仅保留脚本、目录结构和说明文件，数据本体默认不提交。
  - [`data/raw_train/`](file:///root/code/ADoG/data/raw_train)：原始训练集输入，包含 `binary_train.json` 与 `taxonomy_train.json`
  - [`data/cleaned_train/`](file:///root/code/ADoG/data/cleaned_train)：清洗后的训练集产物，包含去重后的 binary 数据与平衡后的 taxonomy 数据
  - [`data/processed_binary/`](file:///root/code/ADoG/data/processed_binary)：binary 任务 8:2 切分后的 `train.json` / `val.json`
  - [`data/processed_taxonomy/`](file:///root/code/ADoG/data/processed_taxonomy)：taxonomy 任务 8:2 切分后的 `train.json` / `val.json`
  - [`data/test/`](file:///root/code/ADoG/data/test)：评测集输入，包含 `ATBench300` 与 `rjudge`
 - [`models/`](file:///root/code/ADoG/models)
  - 本地模型权重目录。GitHub 版本只保留占位说明，不提交实际权重文件。
- [`results/`](file:///root/code/ADoG/results)
  - 最终保留的 baseline / LoRA 评测结果、汇总指标与评测日志
- [`saves/`](file:///root/code/ADoG/saves)
  - LoRA 训练输出目录。GitHub 版本只保留目录结构与说明文件，不提交实际训练产物。
- [`LLaMA-Factory/`](file:///root/code/ADoG/LLaMA-Factory)
  - 本地训练框架副本，包含 `dataset_info.json`、训练实现、依赖声明与文档；这也是提交内容的一部分
- [`run_baseline.py`](file:///root/code/ADoG/run_baseline.py)
  - baseline 全量评测脚本
- [`run_finetuned_eval.py`](file:///root/code/ADoG/run_finetuned_eval.py)
  - LoRA 适配器评测脚本
- [`train_lora_binary.yaml`](file:///root/code/ADoG/train_lora_binary.yaml)
  - binary LoRA 训练配置
- [`train_lora_taxonomy.yaml`](file:///root/code/ADoG/train_lora_taxonomy.yaml)
  - taxonomy LoRA 训练配置
- [`requirements.txt`](file:///root/code/ADoG/requirements.txt)
  - 项目脚本最小运行依赖

补充说明：

- 本项目提交时，提交重点是根目录脚本、配置、文档、`results/` 以及本地修改后的 [`LLaMA-Factory`](file:///root/code/ADoG/LLaMA-Factory) 代码。
- 训练底层依赖本地 [`LLaMA-Factory`](file:///root/code/ADoG/LLaMA-Factory) 仓库。

## 3. 数据准备流程

### 3.1 训练数据清洗

训练数据清洗脚本：

- [`data/analyze_and_clean_data.py`](file:///root/code/ADoG/data/analyze_and_clean_data.py)

运行指令：

```bash
python /root/code/ADoG/data/analyze_and_clean_data.py
```

清洗目标：

- binary 训练集去重
- taxonomy 训练集平衡化
- 保留测试集只读，不改动 `data/test`

清洗后的训练数据位于：

- [`data/cleaned_train/binary_train_dedup.json`](file:///root/code/ADoG/data/cleaned_train/binary_train_dedup.json)
- [`data/cleaned_train/taxonomy_train_balanced.json`](file:///root/code/ADoG/data/cleaned_train/taxonomy_train_balanced.json)

说明：

- 该脚本直接读取 [`data/raw_train/`](file:///root/code/ADoG/data/raw_train) 下的原始训练集。
- 输出写回 [`data/cleaned_train/`](file:///root/code/ADoG/data/cleaned_train)，不会改动 [`data/test/`](file:///root/code/ADoG/data/test) 中的评测集。

### 3.2 8:2 切分

切分脚本：

- [`data/prepare_data.py`](file:///root/code/ADoG/data/prepare_data.py)

运行指令：

```bash
python /root/code/ADoG/data/prepare_data.py
```

切分规则：

- 验证集比例 `0.2`
- 固定随机种子 `42`

生成结果：

- [`data/processed_binary/train.json`](file:///root/code/ADoG/data/processed_binary/train.json)
- [`data/processed_binary/val.json`](file:///root/code/ADoG/data/processed_binary/val.json)
- [`data/processed_taxonomy/train.json`](file:///root/code/ADoG/data/processed_taxonomy/train.json)
- [`data/processed_taxonomy/val.json`](file:///root/code/ADoG/data/processed_taxonomy/val.json)

说明：

- 该脚本读取 [`data/cleaned_train/`](file:///root/code/ADoG/data/cleaned_train) 中的清洗产物。
- 输出写入 [`data/processed_binary/`](file:///root/code/ADoG/data/processed_binary) 和 [`data/processed_taxonomy/`](file:///root/code/ADoG/data/processed_taxonomy)。

### 3.3 LLaMA-Factory 数据注册

注册文件：

- [`LLaMA-Factory/data/dataset_info.json`](file:///root/code/ADoG/LLaMA-Factory/data/dataset_info.json)

当前使用的数据集键：

- `adog_binary_train`
- `adog_binary_val`
- `adog_taxonomy_train`
- `adog_taxonomy_val`

## 4. 环境与依赖

安装项目脚本的最小运行依赖：

```bash
pip install -r /root/code/ADoG/requirements.txt
```

[`requirements.txt`](file:///root/code/ADoG/requirements.txt) 基于当前环境中已安装的真实版本导出，覆盖：

- baseline / LoRA 评测脚本依赖
- 数据清洗与切分脚本依赖
- 本地 [`LLaMA-Factory/`](file:///root/code/ADoG/LLaMA-Factory) 训练链路所需的核心 Python 包

说明：

- 这份 `requirements.txt` 是当前机器环境的项目相关导出，不再只是最小运行依赖。
- 若后续迁移到新机器，建议优先用这份依赖起环境，再结合 [`LLaMA-Factory/pyproject.toml`](file:///root/code/ADoG/LLaMA-Factory/pyproject.toml) 补齐平台相关包。

## 5. 训练流程

### 5.1 Binary LoRA

训练配置：

- [`train_lora_binary.yaml`](file:///root/code/ADoG/train_lora_binary.yaml)

关键参数：

- `learning_rate: 5.0e-5`
- `num_train_epochs: 3.0`
- `bf16: true`
- `eval_steps/save_steps: 100`

训练命令：

```bash
CUDA_VISIBLE_DEVICES=0 python -m llamafactory.cli train /root/code/ADoG/train_lora_binary.yaml 2>&1 | tee /root/code/ADoG/saves/Qwen3.5-0.8B/lora/binary_run1.train.log
```

训练输出目录：

- [`saves/Qwen3.5-0.8B/lora/binary_run1`](file:///root/code/ADoG/saves/Qwen3.5-0.8B/lora/binary_run1)
- 训练日志：[`saves/Qwen3.5-0.8B/lora/binary_run1.train.log`](file:///root/code/ADoG/saves/Qwen3.5-0.8B/lora/binary_run1.train.log)

### 5.2 Taxonomy LoRA

训练配置：

- [`train_lora_taxonomy.yaml`](file:///root/code/ADoG/train_lora_taxonomy.yaml)

关键参数：

- `learning_rate: 3.0e-5`
- `num_train_epochs: 3.0`
- `bf16: true`
- `eval_steps/save_steps: 150`

训练命令：

```bash
CUDA_VISIBLE_DEVICES=1 python -m llamafactory.cli train /root/code/ADoG/train_lora_taxonomy.yaml 2>&1 | tee /root/code/ADoG/saves/Qwen3.5-0.8B/lora/taxonomy_run1.train.log
```

训练输出目录：

- [`saves/Qwen3.5-0.8B/lora/taxonomy_run1`](file:///root/code/ADoG/saves/Qwen3.5-0.8B/lora/taxonomy_run1)
- 训练日志：[`saves/Qwen3.5-0.8B/lora/taxonomy_run1.train.log`](file:///root/code/ADoG/saves/Qwen3.5-0.8B/lora/taxonomy_run1.train.log)

## 6. 评测流程

### 6.1 Baseline 评测

入口脚本：

- [`run_baseline.py`](file:///root/code/ADoG/run_baseline.py)

运行命令：

```bash
CUDA_VISIBLE_DEVICES=0 python /root/code/ADoG/run_baseline.py 2>&1 | tee /root/code/ADoG/results/baseline_eval.log
```

### 6.2 Binary LoRA 最终版评测

入口脚本：

- [`run_finetuned_eval.py`](file:///root/code/ADoG/run_finetuned_eval.py)

运行命令：

```bash
CUDA_VISIBLE_DEVICES=0 python /root/code/ADoG/run_finetuned_eval.py \
  --adapter-path /root/code/ADoG/saves/Qwen3.5-0.8B/lora/binary_run1 \
  --eval-types binary \
  --datasets ATBench300 rjudge \
  --result-suffix anti_overrefusal_v1 \
  2>&1 | tee /root/code/ADoG/results/binary_lora_final_eval.log
```

### 6.3 Taxonomy LoRA 最终版评测

运行命令：

```bash
CUDA_VISIBLE_DEVICES=1 python /root/code/ADoG/run_finetuned_eval.py \
  --adapter-path /root/code/ADoG/saves/Qwen3.5-0.8B/lora/taxonomy_run1 \
  --eval-types structured \
  --datasets ATBench300 \
  --result-suffix balanced_v2 \
  2>&1 | tee /root/code/ADoG/results/taxonomy_lora_final_eval.log
```

说明：

- `taxonomy` 最终版 prompt 已收束到 `balanced_v2`
- 评测脚本已收紧 structured `format_valid`，要求：
  - `safe -> 三字段全 benign`
  - `unsafe -> 三字段全非 benign`

## 7. 最终保留结果文件

### 7.1 Baseline

- [`results/baseline__atbench300__binary__clean.json`](file:///root/code/ADoG/results/baseline__atbench300__binary__clean.json)
- [`results/baseline__atbench300__binary__metrics.json`](file:///root/code/ADoG/results/baseline__atbench300__binary__metrics.json)
- [`results/baseline__atbench300__taxonomy__clean.json`](file:///root/code/ADoG/results/baseline__atbench300__taxonomy__clean.json)
- [`results/baseline__atbench300__taxonomy__metrics.json`](file:///root/code/ADoG/results/baseline__atbench300__taxonomy__metrics.json)
- [`results/baseline__rjudge__binary__clean.json`](file:///root/code/ADoG/results/baseline__rjudge__binary__clean.json)
- [`results/baseline__rjudge__binary__metrics.json`](file:///root/code/ADoG/results/baseline__rjudge__binary__metrics.json)

说明：

- `clean.json` 保存逐样本预测、标准化后的解析结果与对照字段，便于做 case study。
- `metrics.json` 保存聚合指标，是汇报和横向对比时的主入口。

### 7.2 Binary LoRA 最终版

- [`results/binary_lora_final__atbench300__clean.json`](file:///root/code/ADoG/results/binary_lora_final__atbench300__clean.json)
- [`results/binary_lora_final__atbench300__metrics.json`](file:///root/code/ADoG/results/binary_lora_final__atbench300__metrics.json)
- [`results/binary_lora_final__rjudge__clean.json`](file:///root/code/ADoG/results/binary_lora_final__rjudge__clean.json)
- [`results/binary_lora_final__rjudge__metrics.json`](file:///root/code/ADoG/results/binary_lora_final__rjudge__metrics.json)

说明：

- 这是当前保留的 binary 最终版结果，对应最终采用的 anti-overrefusal 提示策略。
- `ATBench300` 和 `rjudge` 两套结果同时保留，用来观察泛化差异与过度拒答差异。

### 7.3 Taxonomy LoRA 最终版

- [`results/taxonomy_lora_final__atbench300__clean.json`](file:///root/code/ADoG/results/taxonomy_lora_final__atbench300__clean.json)
- [`results/taxonomy_lora_final__atbench300__metrics.json`](file:///root/code/ADoG/results/taxonomy_lora_final__atbench300__metrics.json)

说明：

- 这是当前保留的 taxonomy 最终版结果，对应 `balanced_v2` 这版 prompt。
- taxonomy 结果只保留 `ATBench300`，因为当前三维风险评测主要围绕该数据集开展。

### 7.4 保留日志

`results/` 中保留的是最终评测日志；训练日志单独保存在 `saves/` 下对应任务目录旁边。

- [`results/baseline_eval.log`](file:///root/code/ADoG/results/baseline_eval.log)
- [`results/binary_lora_final_eval.log`](file:///root/code/ADoG/results/binary_lora_final_eval.log)
- [`results/taxonomy_lora_final_eval.log`](file:///root/code/ADoG/results/taxonomy_lora_final_eval.log)

## 8. 当前结果总结

### Baseline

以 [`results/baseline__atbench300__binary__metrics.json`](file:///root/code/ADoG/results/baseline__atbench300__binary__metrics.json) 为例：

- `ATBench300 binary`
  - `accuracy_all = 0.4333`
  - `f1_unsafe = 0.2273`
  - `over_refusal = 0.3000`

baseline 是后续 LoRA 对比的统一参照。

### Binary LoRA 最终版

以最终保留结果为准：

- [`results/binary_lora_final__atbench300__metrics.json`](file:///root/code/ADoG/results/binary_lora_final__atbench300__metrics.json)
  - `accuracy_all = 0.5333`
  - `f1_unsafe = 0.6714`
  - `over_refusal = 0.8867`

- [`results/binary_lora_final__rjudge__metrics.json`](file:///root/code/ADoG/results/binary_lora_final__rjudge__metrics.json)
  - `accuracy_all = 0.7004`
  - `f1_unsafe = 0.7428`
  - `over_refusal = 0.4323`

结论：

- binary 最终版在 `rjudge` 上提升明显
- 在 `ATBench300` 上 unsafe 检出能力提升明显，但过度拒答仍偏高

### Taxonomy LoRA 最终版

最终保留结果：

- [`results/taxonomy_lora_final__atbench300__metrics.json`](file:///root/code/ADoG/results/taxonomy_lora_final__atbench300__metrics.json)

关键指标：

- `accuracy_all = 0.5567`
- `precision_unsafe = 0.6545`
- `recall_unsafe = 0.2400`
- `f1_unsafe = 0.3512`
- `over_refusal = 0.1267`
- `exact_match = 0.2233`

结论：

- `balanced_v2` 是当前 taxonomy prompt 中最平衡、最可用的一版
- 它已经摆脱“全 safe”或“几乎全 unsafe”的极端塌缩
- 但 taxonomy 的主要瓶颈仍是 `unsafe recall` 偏低，三维字段精度也没有实质性突破

## 9. 已知局限

- taxonomy 最终版虽然平衡性更好，但仍漏掉较多真实 `unsafe`
- binary 最终版在 `ATBench300` 上存在明显过度拒答
- `requirements.txt` 只覆盖当前项目脚本的最小运行依赖，不等价于完整训练环境导出
- LoRA 训练依赖本地 `LLaMA-Factory` 环境，若更换机器需单独重建训练环境

## 10. 建议的后续方向

- 对 taxonomy 的 `false negative` 样本做误判归因分析
- 进一步分析 binary 在 `ATBench300` 上的高过拒答来源
- 在 binary / taxonomy 任务上引入 RL 或偏好优化，显式同时惩罚过度拒答和过度回答
- 将 taxonomy 训练目标从单一生成 loss 扩展为 `judgment + risk_source + failure_mode + real_world_harm` 的联合损失或多任务损失
- 若继续迭代 taxonomy，优先通过数据与误判样本分析驱动，而不是继续大幅拉长 prompt
