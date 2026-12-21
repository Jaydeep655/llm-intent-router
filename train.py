"""Fine-tune Qwen2.5-0.5B with LoRA to route banking support messages to one of 77 intents.

Dataset: Banking77 (PolyAI, CC BY 4.0): 10,003 training and 3,080 test messages.
1,000 training messages are held out for validation; the test set is used once, at the end.

    pip install -r requirements-train.txt
    python train.py            # resumes from the last checkpoint if interrupted
"""
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments)
from transformers.trainer_utils import get_last_checkpoint

BASE = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B")
OUT = Path(os.environ.get("OUT_DIR", "checkpoints"))
FINAL = Path(os.environ.get("FINAL_DIR", "finetuned"))
MAX_LEN = 64
SEED = 42

torch.manual_seed(SEED)
data = load_dataset("PolyAI/banking77")
labels = data["train"].features["label"].names
split = data["train"].train_test_split(test_size=1000, seed=SEED, stratify_by_column="label")
train, val, test = split["train"], split["test"], data["test"]

tokenizer = AutoTokenizer.from_pretrained(BASE)
tokenizer.pad_token = tokenizer.eos_token


def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=MAX_LEN)


train, val, test = (d.map(tokenize, batched=True, remove_columns=["text"]) for d in (train, val, test))

model = AutoModelForSequenceClassification.from_pretrained(
    BASE, num_labels=len(labels), id2label=dict(enumerate(labels)), label2id={l: i for i, l in enumerate(labels)},
    torch_dtype=torch.float32)
model.config.pad_token_id = tokenizer.pad_token_id
model = get_peft_model(model, LoraConfig(
    task_type="SEQ_CLS", r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], modules_to_save=["score"]))
model.print_trainable_parameters()


def metrics(pred):
    y = pred.label_ids
    p = pred.predictions.argmax(-1)
    return {"accuracy": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro")}


args = TrainingArguments(
    output_dir=str(OUT), num_train_epochs=2, group_by_length=True, learning_rate=2e-4, per_device_train_batch_size=16,
    per_device_eval_batch_size=64, warmup_ratio=0.05, lr_scheduler_type="cosine", weight_decay=0.01,
    eval_strategy="epoch", save_strategy="steps", save_steps=100, save_total_limit=2,
    logging_steps=25, report_to=[], seed=SEED, use_cpu=True, dataloader_num_workers=0)
trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                  data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=metrics)

start = time.time()
trainer.train(resume_from_checkpoint=get_last_checkpoint(OUT) if OUT.exists() else None)
minutes = (time.time() - start) / 60

test_out = trainer.predict(test)
result = {k.replace("test_", ""): v for k, v in test_out.metrics.items() if k in ("test_accuracy", "test_macro_f1")}
result.update(test_messages=len(test), train_messages=len(train), train_minutes=round(minutes, 1),
              trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad))
print(result)

merged = model.merge_and_unload()
merged.save_pretrained(FINAL)
tokenizer.save_pretrained(FINAL)
np.save(FINAL / "test_predictions.npy", test_out.predictions.argmax(-1))
(FINAL / "test_metrics.json").write_text(json.dumps(result, indent=2))
