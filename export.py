"""After train.py: copy the LoRA adapter into adapter/ and write results/ for the app and README.

    python export.py CHECKPOINTS_DIR FINETUNED_DIR
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from transformers.trainer_utils import get_last_checkpoint

ckpts, final = Path(sys.argv[1]), Path(sys.argv[2])
last = Path(get_last_checkpoint(ckpts))
out = Path("adapter")
out.mkdir(exist_ok=True)
for f in ("adapter_config.json", "adapter_model.safetensors"):
    shutil.copy(last / f, out / f)
data = load_dataset("PolyAI/banking77")
labels = data["train"].features["label"].names
(out / "labels.json").write_text(json.dumps(labels))

m = json.loads((final / "test_metrics.json").read_text())
Path("results").mkdir(exist_ok=True)
Path("results/finetuned_qwen_lora.json").write_text(json.dumps({
    "model": "finetuned_qwen_lora", "accuracy": round(m["accuracy"], 4), "macro_f1": round(m["macro_f1"], 4),
    "test_messages": m["test_messages"], "trainable_params": m["trainable_params"],
    "train_minutes": m["train_minutes"], "checkpoint": last.name}, indent=2))

# test messages the fine-tuned model got right and the TF-IDF baseline got wrong
split = data["train"].train_test_split(test_size=1000, seed=42, stratify_by_column="label")
vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
clf = LogisticRegression(C=20, max_iter=3000).fit(vec.fit_transform(split["train"]["text"]), split["train"]["label"])
test = data["test"]
tf_pred = clf.predict(vec.transform(test["text"]))
ft_pred = np.load(final / "test_predictions.npy")
y = np.array(test["label"])
idx = np.where((ft_pred == y) & (tf_pred != y))[0]
both_wrong = int(((ft_pred != y) & (tf_pred != y)).sum())
rng = np.random.default_rng(0)
pick = rng.choice(idx, size=min(15, len(idx)), replace=False)
Path("results/examples.json").write_text(json.dumps([
    {"Message": test[int(i)]["text"], "Correct intent": labels[y[i]], "TF-IDF said": labels[tf_pred[i]]}
    for i in pick], indent=2))
print({"adapter_from": last.name, **m, "only_finetuned_right": len(idx),
       "only_tfidf_right": int(((ft_pred != y) & (tf_pred == y)).sum()), "both_wrong": both_wrong})
print("adapter size MB", round(sum(p.stat().st_size for p in out.iterdir()) / 1e6, 1))
