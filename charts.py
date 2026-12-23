"""Draw the README charts from the saved test predictions: pip install matplotlib, python charts.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
DOCS = HERE / "docs"
DOCS.mkdir(exist_ok=True)
data = json.loads((DOCS / "test_predictions.json").read_text())
labels = json.loads((HERE / "adapter" / "labels.json").read_text())
y, ft, tf = (np.array(data[k]) for k in ("truth", "finetuned", "tfidf"))
name = [l.replace("_", " ").rstrip("?") for l in labels]
PURPLE, GREY = "#6D28D9", "#94A3B8"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})

per = np.array([[(p[y == i] == i).mean() for p in (ft, tf)] for i in range(len(labels))])
summary = {"accuracy_finetuned": round(float((ft == y).mean()), 4), "accuracy_tfidf": round(float((tf == y).mean()), 4),
           "errors_finetuned": int((ft != y).sum()), "errors_tfidf": int((tf != y).sum()),
           "only_finetuned_right": int(((ft == y) & (tf != y)).sum()), "only_tfidf_right": int(((ft != y) & (tf == y)).sum()),
           "both_wrong": int(((ft != y) & (tf != y)).sum()),
           "intents_better": int((per[:, 0] > per[:, 1]).sum()), "intents_worse": int((per[:, 0] < per[:, 1]).sum()),
           "intents_over_90": [int((per[:, 0] >= .9).sum()), int((per[:, 1] >= .9).sum())]}
pairs = {}
for t, p in zip(y[ft != y], ft[ft != y]):
    pairs[(int(t), int(p))] = pairs.get((int(t), int(p)), 0) + 1
top = sorted(pairs.items(), key=lambda kv: -kv[1])[:8]
summary["top_confusions"] = [{"actual": labels[a], "predicted": labels[b], "messages": n} for (a, b), n in top]
(DOCS / "error_analysis.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6))
bars = a.barh(["TF-IDF", "Fine-tuned Qwen"], [summary["errors_tfidf"], summary["errors_finetuned"]], color=[GREY, PURPLE], height=.55)
a.bar_label(bars, padding=4)
a.set(title=f"Misrouted messages out of {len(y):,}", xlim=(0, 390))
vals = [int(((ft == y) & (tf == y)).sum()), summary["only_finetuned_right"], summary["only_tfidf_right"], summary["both_wrong"]]
bars = b.barh(["Both right", "Only fine-tuned right", "Only TF-IDF right", "Both wrong"][::-1], vals[::-1], color=["#CBD5E1", GREY, PURPLE, "#DDD6FE"], height=.6)
b.bar_label(bars, padding=4, fmt="{:,.0f}")
b.set(title="Where the two models agree", xlim=(0, 3100))
fig.tight_layout()
fig.savefig(DOCS / "comparison.png")

worst = np.argsort(per[:, 0])[:12][::-1]
fig, ax = plt.subplots(figsize=(9, 5.2))
pos = np.arange(len(worst))
ax.barh(pos + .2, per[worst, 0], .38, color=PURPLE, label="Fine-tuned Qwen")
ax.barh(pos - .2, per[worst, 1], .38, color=GREY, label="TF-IDF")
ax.set_yticks(pos, [name[i] for i in worst])
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
ax.set(title="The 12 hardest intents for the fine-tuned model", xlabel="Share of the intent's 40 test messages routed correctly", xlim=(0, 1))
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.4, -.14), ncol=2)
fig.tight_layout()
fig.savefig(DOCS / "hardest_intents.png")

fig, ax = plt.subplots(figsize=(9, 3.8))
bars = ax.barh([f"{name[a]}  →  {name[b]}" for (a, b), _ in top][::-1], [n for _, n in top][::-1], color=PURPLE)
ax.bar_label(bars, padding=3)
ax.set(title="Most common mix-ups (actual → predicted)", xlabel="Test messages")
fig.tight_layout()
fig.savefig(DOCS / "mixups.png")
