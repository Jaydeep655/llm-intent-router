# Banking intent router: fine-tuned LLM vs a classic baseline

**Live demo:** https://jaydeep-intent-router.streamlit.app

Support teams need each incoming message routed to the right queue. This project fine-tunes
**Qwen2.5-0.5B with LoRA** to classify customer messages into the 77 intents of the
[Banking77](https://huggingface.co/datasets/PolyAI/banking77) dataset, and asks whether that beats a much
cheaper TF-IDF model trained on exactly the same data.

## Results (3,080 held-out test messages, scored once)

| Model | Accuracy | Macro F1 | Trained weights | Cost to run |
|---|---|---|---|---|
| **Qwen2.5-0.5B + LoRA (fine-tuned)** | **92.1%** | **0.921** | 2.2M (0.45%), 60 min on a laptop CPU | needs a 0.5B model in memory |
| TF-IDF + logistic regression | 89.1% | 0.891 | all, under a minute | microseconds per message |

Validation accuracy rose from 88.7% after epoch 1 to 90.2% after epoch 2. On the test set the fine-tuned model
fixed 185 messages TF-IDF got wrong and missed 92 that TF-IDF got right; both missed 152. Its wins are messages
that share words with the wrong intent, such as *"If I don't want a physical card can I get a virtual version?"*
(TF-IDF said `order_physical_card`). The takeaway: fine-tuning buys about 3 points (a 28% cut in errors) at a much
higher serving cost, which is worth it when a misrouted ticket is expensive.

## How it was trained

- **Split:** 9,003 training messages, 1,000 held out for validation (stratified), and the official 3,080-message
  test set used only for the final score.
- **Model:** `AutoModelForSequenceClassification` on Qwen2.5-0.5B. LoRA rank 16, alpha 32, dropout 0.05 on the
  q, k, v and o projections; the classification head is trained in full. About 2.2M trainable weights (0.45%).
- **Training:** 2 epochs, learning rate 2e-4, cosine schedule, batch 16, length-grouped batches, on a laptop CPU.
- **Baseline:** word and bigram TF-IDF with logistic regression (`baselines.py tfidf`).
- **Prompted LLM baseline:** `baselines.py prompt` scores a large model on Groq given only the 77 intent names.

```bash
pip install -r requirements-train.txt
python train.py          # LoRA fine-tune, then scores the test set
python export.py checkpoints finetuned   # copies the adapter and writes results/
python baselines.py tfidf
```

## Serving

The repository holds only the **LoRA adapter (about 9 MB)**, not the model. The Streamlit app downloads the base
model from Hugging Face, merges the adapter and runs in bfloat16 so it fits free hosting. Each prediction shows the
top three intents, the team it routes to, its confidence (below 60% goes to a human triage queue) and what the
TF-IDF baseline would have said.

Built by [Jaydeep Dandiwala](https://github.com/Jaydeep655). Banking77 is by PolyAI, licensed CC BY 4.0.
