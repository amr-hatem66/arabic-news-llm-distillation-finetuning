---
library_name: peft
license: apache-2.0
base_model: Qwen/Qwen2.5-1.5B-Instruct
tags:
- base_model:adapter:Qwen/Qwen2.5-1.5B-Instruct
- llama-factory
- lora
- transformers
pipeline_tag: text-generation
model-index:
- name: news-finetune-Amrr
  results: []
---

<!-- This model card has been generated automatically according to the information the Trainer had access to. You
should probably proofread and complete it, then remove this comment. -->

# news-finetune-Amrr

This model is a fine-tuned version of [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) on an unknown dataset.
It achieves the following results on the evaluation set:
- Loss: 0.3579

## Model description

More information needed

## Intended uses & limitations

More information needed

## Training and evaluation data

More information needed

## Training procedure

### Training hyperparameters

The following hyperparameters were used during training:
- learning_rate: 0.0001
- train_batch_size: 1
- eval_batch_size: 1
- seed: 42
- distributed_type: multi-GPU
- num_devices: 2
- gradient_accumulation_steps: 4
- total_train_batch_size: 8
- total_eval_batch_size: 2
- optimizer: Use OptimizerNames.ADAMW_TORCH_FUSED with betas=(0.9,0.999) and epsilon=1e-08 and optimizer_args=No additional optimizer arguments
- lr_scheduler_type: cosine
- lr_scheduler_warmup_steps: 0.1
- num_epochs: 3.0

### Training results

| Training Loss | Epoch  | Step | Validation Loss |
|:-------------:|:------:|:----:|:---------------:|
| 0.4459        | 0.2963 | 100  | 0.3996          |
| 0.3983        | 0.5926 | 200  | 0.3723          |
| 0.4314        | 0.8889 | 300  | 0.3557          |
| 0.2963        | 1.1837 | 400  | 0.3515          |
| 0.3177        | 1.48   | 500  | 0.3481          |
| 0.3101        | 1.7763 | 600  | 0.3432          |
| 0.1837        | 2.0711 | 700  | 0.3530          |
| 0.2041        | 2.3674 | 800  | 0.3596          |
| 0.1715        | 2.6637 | 900  | 0.3571          |
| 0.1769        | 2.96   | 1000 | 0.3581          |
| 0.1872        | 3.0    | 1014 | 0.3579          |


### Framework versions

- PEFT 0.18.1
- Transformers 5.17.0
- Pytorch 2.11.0+cu130
- Datasets 4.0.0
- Tokenizers 0.23.3