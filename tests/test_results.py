"""Checks on the published artefacts. They need no model download."""
import json
from pathlib import Path

import pytest

from routing import team

ROOT = Path(__file__).parent.parent
read = lambda path: json.loads((ROOT / path).read_text(encoding="utf-8"))
labels = read("adapter/labels.json")
preds = read("docs/test_predictions.json")


def test_adapter_matches_the_task():
    config = read("adapter/adapter_config.json")
    assert len(labels) == len(set(labels)) == 77
    assert config["base_model_name_or_path"] == "Qwen/Qwen2.5-0.5B" and config["r"] == 16


@pytest.mark.parametrize("key, file", [("finetuned", "finetuned_qwen_lora"), ("tfidf", "tfidf_logreg")])
def test_published_accuracy_matches_the_saved_predictions(key, file):
    assert len(preds["truth"]) == len(preds[key]) == 3080
    right = sum(a == b for a, b in zip(preds["truth"], preds[key]))
    assert right / 3080 == pytest.approx(read(f"results/{file}.json")["accuracy"], abs=0.0005)


@pytest.mark.parametrize("intent", ["compromised_card", "lost_or_stolen_card", "card_payment_not_recognised"])
def test_risky_intents_go_to_the_fraud_team(intent):
    assert intent in labels and team(intent) == "Fraud and security"


def test_every_results_file_can_be_shown_in_the_app():
    for path in (ROOT / "results").glob("*.json"):
        if path.stem != "examples":  # the app reads all the others as model scores
            assert {"accuracy", "macro_f1"} <= set(read(f"results/{path.name}"))
