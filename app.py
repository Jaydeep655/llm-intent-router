import json
import os
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

import ui

st.set_page_config(page_title="LLM Intent Router", page_icon=":material/alt_route:", layout="wide")
ui.setup("#6D28D9", "#EDE9FE")
HERE = Path(__file__).parent
BASE = os.environ.get("BASE_MODEL", "Qwen/Qwen2.5-0.5B")
EXAMPLES = ["I still haven't received my new card, it's been two weeks",
            "Why was I charged a fee for taking out cash?",
            "Someone in another country used my card and I don't recognise the payment",
            "My transfer to my landlord is showing as pending since yesterday",
            "Can I top up my account with Apple Pay?",
            "What exchange rate do you use if I pay in euros?"]
TEAMS = [("Fraud and security", ["compromised", "stolen", "lost_or_stolen", "unrecognised", "not_recognised", "disposable", "passcode",
                                 "pin", "verify", "identity", "why_verify"]),
         ("Cards", ["card"]), ("Transfers", ["transfer", "beneficiary", "receiving_money"]),
         ("Top-ups", ["top_up", "topping_up"]), ("Cash and ATM", ["cash", "atm"]),
         ("Payments and FX", ["exchange", "currenc", "fiat", "payment", "direct_debit", "refund", "extra_charge",
                              "pending", "declined", "reverted", "balance"]),
         ("Account", ["account", "age_limit", "country_support", "edit_personal", "terminate", "apple_pay",
                      "virtual", "get_physical"])]


def team(intent):
    return next((t for t, keys in TEAMS if any(k in intent for k in keys)), "General support")


def pretty(intent):
    return intent.replace("_", " ").capitalize()


@st.cache_resource(show_spinner="Loading the fine-tuned model (first visit takes about a minute)...")
def load_model():
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.set_num_threads(2)
    cfg = json.loads((HERE / "adapter" / "labels.json").read_text())
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.pad_token = tok.eos_token
    base = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=len(cfg), id2label=dict(enumerate(cfg)), torch_dtype=torch.bfloat16)
    base.config.pad_token_id = tok.pad_token_id
    model = PeftModel.from_pretrained(base, HERE / "adapter").merge_and_unload().eval()
    return tok, model, cfg


@st.cache_resource(show_spinner="Training the TF-IDF baseline...")
def load_baseline():
    from datasets import load_dataset
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    d = load_dataset("PolyAI/banking77")
    tr = d["train"].train_test_split(test_size=1000, seed=42, stratify_by_column="label")["train"]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    clf = LogisticRegression(C=20, max_iter=3000).fit(vec.fit_transform(tr["text"]), tr["label"])
    return vec, clf


def predict(text):
    tok, model, labels = load_model()
    with torch.inference_mode():
        logits = model(**tok([text], return_tensors="pt", truncation=True, max_length=64)).logits[0].float()
    p = torch.softmax(logits, -1)
    top = torch.topk(p, 3)
    return [(labels[i], float(v)) for v, i in zip(top.values, top.indices)]


ui.hero("Fine-tuning", "Banking intent router",
        "Qwen2.5-0.5B fine-tuned with LoRA to route customer messages to one of 77 banking intents, so each "
        "ticket reaches the right team. It is compared with a classic TF-IDF model trained on the same data.",
        ["Qwen2.5-0.5B", "LoRA (PEFT)", "Hugging Face Transformers", "Banking77", "scikit-learn", "Streamlit"])

results = {p.stem: json.loads(p.read_text()) for p in sorted((HERE / "results").glob("*.json")) if p.stem != "examples"}
ft, tf = results.get("finetuned_qwen_lora", {}), results.get("tfidf_logreg", {})
if ft and tf:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fine-tuned accuracy", f"{ft['accuracy']:.1%}", f"{(ft['accuracy'] - tf['accuracy']) * 100:+.1f} pts vs TF-IDF")
    c2.metric("TF-IDF baseline", f"{tf['accuracy']:.1%}")
    c3.metric("Macro F1 (fine-tuned)", f"{ft['macro_f1']:.3f}")
    c4.metric("Weights trained", f"{ft['trainable_params'] / 1e6:.1f}M of 494M")
    ui.hint(f"Scored once on the {ft['test_messages']:,} held-out Banking77 test messages.")

st.write("")
left, right = st.columns([3, 2], gap="large")
with left:
    st.markdown("#### Route a message")
    cols = st.columns(3)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 3].button(ex[:38] + "...", key=f"ex{i}", help=ex, use_container_width=True):
            st.session_state.msg = ex
    text = st.text_area("Customer message", key="msg", height=110, max_chars=300,
                        placeholder="e.g. My card payment was declined at the supermarket")
    go = st.button("Route message", type="primary", use_container_width=True, disabled=not text.strip())

with right:
    st.markdown("#### Result")
    if go and text.strip():
        preds = predict(text)
        vec, clf = load_baseline()
        base_label = load_model()[2][int(clf.predict(vec.transform([text]))[0])]
        intent, conf = preds[0]
        ui.html(f'<div class="app-card"><p class="app-label">Intent</p>'
                f'<p class="app-big app-word" style="font-size:1.6rem">{escape(pretty(intent))}</p>'
                f'<span class="app-pill tone-info">Route to: {escape(team(intent))}</span> '
                f'<span class="app-pill {"tone-good" if conf >= 0.6 else "tone-warn"}">{conf:.0%} confident</span>'
                + "".join(f'<p class="app-hint" style="margin-top:.8rem">{escape(pretty(l))} · {v:.0%}</p>'
                          f'<div class="app-meter" style="margin-top:.2rem"><span style="width:{v * 100:.0f}%"></span></div>'
                          for l, v in preds) + "</div>")
        same = base_label == intent
        ui.html(f'<div class="app-card"><p class="app-label">TF-IDF baseline says</p><h3>{escape(pretty(base_label))}</h3>'
                f'<p class="app-hint">{"Agrees with the fine-tuned model." if same else "Disagrees with the fine-tuned model."}</p></div>')
        if conf < 0.6:
            ui.hint("Low confidence: in production this message would go to a human triage queue.")
    else:
        ui.html('<div class="app-card"><p class="app-label">Waiting for a message</p>'
                '<p class="app-hint">Pick an example or write your own, then press Route message.</p></div>')

st.markdown("#### How the models compare")
rows = [{"Model": {"finetuned_qwen_lora": "Qwen2.5-0.5B + LoRA (fine-tuned)", "tfidf_logreg": "TF-IDF + logistic regression"}
         .get(k, k.replace("_", " ")), "Accuracy": r["accuracy"], "Macro F1": r["macro_f1"],
         "Test messages": r.get("messages", r.get("test_messages", 3080))} for k, r in results.items()]
if rows:
    st.dataframe(pd.DataFrame(rows).sort_values("Accuracy", ascending=False), hide_index=True, use_container_width=True,
                 column_config={"Accuracy": st.column_config.NumberColumn(format="%.3f"),
                                "Macro F1": st.column_config.NumberColumn(format="%.3f")})
wins = HERE / "results" / "examples.json"
if wins.exists():
    with st.expander("Test messages where only the fine-tuned model was right"):
        st.dataframe(pd.DataFrame(json.loads(wins.read_text())), hide_index=True, use_container_width=True)

with st.expander("How it was trained"):
    st.markdown("""
- **Data:** Banking77 (PolyAI, CC BY 4.0): 13,083 real customer messages in 77 intents. 1,000 training messages
  are held out for validation; the 3,080 test messages are scored once, at the end.
- **Model:** Qwen2.5-0.5B with a classification head. **LoRA** (rank 16) on the attention projections, so only
  about 0.45% of the weights are trained; the head is trained in full.
- **Training:** 2 epochs, learning rate 2e-4 with cosine decay, batch 16, on a laptop CPU.
- **Serving:** the repository holds only the small adapter. The app downloads the base model and merges the
  adapter at start-up, in bfloat16 to fit free hosting.
""")

ui.footer("llm-intent-router")
