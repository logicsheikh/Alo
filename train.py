"""LoRA fine-tune of a small open model. Runs on CPU (GitHub Actions) or GPU (Colab/Kaggle)."""
import os

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

BASE = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
STEPS = int(os.getenv("MAX_STEPS", "300"))

tokenizer = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
dataset = load_dataset("json", data_files="data/train.jsonl", split="train")

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=dataset,
    peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]),
    args=SFTConfig(output_dir="out", max_steps=STEPS, per_device_train_batch_size=4,
                   learning_rate=2e-4, max_length=512, logging_steps=10, save_strategy="no",
                   report_to="none", bf16=False, fp16=False),
)
trainer.train()
trainer.save_model("alo-lora")
tokenizer.save_pretrained("alo-lora")
