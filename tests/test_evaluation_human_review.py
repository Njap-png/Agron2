import json

import pytest

from evaluation.human_review import (
    build_human_review_queue,
    save_human_review_queue,
)


def test_review_queue_is_unscored_and_blinds_model_metadata(tmp_path):
    reports = {
        "instruction_following": {
            "run_metadata": {"model_fingerprint": "private-model-id"},
            "results": [
                {
                    "case_id": "format_01",
                    "category": "formatting",
                    "prompt": "Give three bullet points.",
                    "response": "- A\n- B\n- C",
                    "reference_answer": "Three items",
                }
            ],
        }
    }
    queue = build_human_review_queue(reports)
    item = queue["items"][0]

    assert queue["total_items"] == 1
    assert queue["review_policy"]["blind_model_identity"] is True
    assert item["status"] == "not_reviewed"
    assert item["reviewer_scores"] == []
    assert item["content"]["response"] == "- A\n- B\n- C"
    assert "run_metadata" not in item
    assert "model_fingerprint" not in json.dumps(queue)


def test_review_queue_preserves_multi_turn_context():
    turns = [
        {"turn": 1, "user_message": "My name is Ada.", "response": "Hello Ada."},
        {"turn": 2, "user_message": "What is my name?", "response": "Ada."},
    ]
    queue = build_human_review_queue({
        "english_conversation": {
            "results": [{"case_id": "context_01", "turns": turns}]
        }
    })
    assert queue["items"][0]["content"]["turns"] == turns
    assert "multi_turn_coherence" in queue["items"][0]["review_dimensions"]


def test_review_queue_rejects_unknown_benchmarks_and_duplicate_ids():
    with pytest.raises(ValueError, match="Unsupported"):
        build_human_review_queue({"unknown": {"results": []}})
    with pytest.raises(ValueError, match="Duplicate"):
        build_human_review_queue({
            "instruction_following": {
                "results": [
                    {"case_id": "same"},
                    {"case_id": "same"},
                ]
            }
        })


def test_review_queue_save_is_machine_readable(tmp_path):
    queue = build_human_review_queue({
        "mathematics_reasoning": {
            "results": [{"case_id": "arithmetic_01", "prompt": "1+1?"}]
        }
    })
    path = save_human_review_queue(queue, tmp_path / "reviews" / "queue.json")
    restored = json.loads(path.read_text(encoding="utf-8"))
    assert restored["schema_version"] == 1
    assert restored["items"][0]["status"] == "not_reviewed"
