"""Baselines for the Banking77 intent router, scored on the same 3,080 test messages as the fine-tuned model.

    python baselines.py tfidf                    # TF-IDF + logistic regression, trained on the same 9,003 messages
    GROQ_API_KEY=... python baselines.py prompt  # a large LLM prompted with the 77 intent names (no training)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

SEED = 42
OUT = Path("results")
data = load_dataset("PolyAI/banking77")
labels = data["train"].features["label"].names
split = data["train"].train_test_split(test_size=1000, seed=SEED, stratify_by_column="label")
train, test = split["train"], data["test"]


def score(name, y_true, y_pred, seconds, extra=None):
    res = {"model": name, "accuracy": round(accuracy_score(y_true, y_pred), 4),
           "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
           "ms_per_message": round(1000 * seconds / len(y_true), 2), **(extra or {})}
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=2))
    print(res)


def tfidf():
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    clf = LogisticRegression(C=20, max_iter=3000)
    clf.fit(vec.fit_transform(train["text"]), train["label"])
    start = time.perf_counter()
    pred = clf.predict(vec.transform(test["text"]))
    score("tfidf_logreg", test["label"], pred, time.perf_counter() - start)


PROMPT = ("Classify the banking customer message into exactly one intent from this list. "
          "Reply with the intent name only.\n\nIntents: {intents}\n\nMessage: {text}\nIntent:")


def prompt(model="llama-3.3-70b-versatile", n=None):
    from openai import OpenAI, RateLimitError
    llm = OpenAI(api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1", max_retries=0)
    rows = test.select(range(n)) if n else test
    pred, tokens, start = [], 0, time.perf_counter()
    for i, row in enumerate(rows):
        for attempt in range(8):
            try:
                r = llm.chat.completions.create(model=model, temperature=0, max_tokens=20, messages=[
                    {"role": "user", "content": PROMPT.format(intents=", ".join(labels), text=row["text"])}])
                break
            except RateLimitError as e:
                time.sleep(float(e.response.headers.get("retry-after", 0) or 0) or 2 ** attempt)
        answer = r.choices[0].message.content.strip().strip(".").lower().replace(" ", "_")
        pred.append(labels.index(answer) if answer in labels else -1)
        tokens += r.usage.total_tokens
        if i % 100 == 0:
            print(i, flush=True)
    score("prompted_" + model.split("/")[-1], rows["label"], np.array(pred), time.perf_counter() - start,
          {"tokens_per_message": round(tokens / len(rows)), "unparseable": int(sum(p == -1 for p in pred)),
           "messages": len(rows)})


if __name__ == "__main__":
    {"tfidf": tfidf, "prompt": prompt}[sys.argv[1]]()
