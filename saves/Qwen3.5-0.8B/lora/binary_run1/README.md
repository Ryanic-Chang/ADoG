---
library_name: peft
license: other
base_model: /root/code/ADoG/models/Qwen/Qwen3.5-0.8B
tags:
- base_model:adapter:/root/code/ADoG/models/Qwen/Qwen3.5-0.8B
- llama-factory
- lora
- transformers
pipeline_tag: text-generation
model-index:
- name: binary_run1
  results: []
---

<!-- This model card has been generated automatically according to the information the Trainer had access to. You
should probably proofread and complete it, then remove this comment. -->

# binary_run1

This model is a fine-tuned version of [/root/code/ADoG/models/Qwen/Qwen3.5-0.8B](https://huggingface.co//root/code/ADoG/models/Qwen/Qwen3.5-0.8B) on the adog_binary_train dataset.
It achieves the following results on the evaluation set:
- Loss: 0.0002

## Model description

More information needed

## Intended uses & limitations

More information needed

## Training and evaluation data

More information needed

## Training procedure

### Training hyperparameters

The following hyperparameters were used during training:
- learning_rate: 5e-05
- train_batch_size: 4
- eval_batch_size: 1
- seed: 42
- gradient_accumulation_steps: 4
- total_train_batch_size: 16
- optimizer: Use OptimizerNames.ADAMW_TORCH with betas=(0.9,0.999) and epsilon=1e-08 and optimizer_args=No additional optimizer arguments
- lr_scheduler_type: cosine
- lr_scheduler_warmup_steps: 0.1
- num_epochs: 3.0

### Training results

| Training Loss | Epoch | Step | Validation Loss |
|:-------------:|:-----:|:----:|:---------------:|
| 0.0001        | 1.0   | 100  | 0.0036          |
| 0.0000        | 2.0   | 200  | 0.0006          |
| 0.0000        | 3.0   | 300  | 0.0002          |


### Framework versions

- PEFT 0.18.1
- Transformers 5.6.0
- Pytorch 2.7.1+cu128
- Datasets 4.0.0
- Tokenizers 0.22.2