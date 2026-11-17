
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from validate_datasets import (
    SUBJECTS, parse_records, inspect_record, load_file_provenance,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_DIR = PROJECT_ROOT / "data" / "manifests"

OUTPUT_PATH = MANIFEST_DIR / "scoring_report.json"

PLACEHOLDERS = [
    "lorem ipsum",
    "insert answer here",
    "insert text here",
    "todo",
    "coming soon",
    "not provided",
]

def normalize(text):
    return re.sub(r"\s+", " ", text).strip().casefold()


def score_record(record):
    """Assign a heuristic quality score from 0 to 100."""

    result = inspect_record(record)

    question = result["question"]
    answer = result["answer"]

    score = 100
    issues = []
    features = []

    # 1. Basic completeness
    if not question:
        score -= 30
        issues.append("Missing question")
    elif len(question) < 20:
        score -= 15
        issues.append("Question is very short")

    if not answer:
        score -= 40
        issues.append("Missing answer")
    elif len(answer) < 50:
        score -= 20
        issues.append("Answer is very short")
    elif len(answer) < 120:
        score -= 10
        issues.append("Answer may lack detail")

    # 2. Placeholder detection
    combined = normalize(question + " " + answer)

    for placeholder in PLACEHOLDERS:
        if placeholder in combined:
            score -= 20
            issues.append("Placeholder text detected")
            break

    # 3. Detect repeated sentences in answers
    sentences = [
        normalize(s)
        for s in re.split(r"[.!?]\s+", answer)
        if len(normalize(s)) > 20
    ]

    if len(sentences) != len(set(sentences)):
        score -= 10
        issues.append("Repeated sentences detected")

    # 4. Detect useful formatting
    if "```" in answer:
        features.append("Code block")

    if re.search(r"\\\[|\\\(|\$\$", answer):
        features.append("Mathematical notation")

    if re.search(r"(?m)^\s*[-*]\s+", answer):
        features.append("Bullet list")

    if re.search(r"(?m)^\s*\d+[.)]\s+", answer):
        features.append("Numbered steps")

    # 5. Detect suspiciously repetitive answers
    words = re.findall(r"\b[a-zA-Z]{3,}\b", answer.lower())

    if len(words) >= 30:
        counts = Counter(words)
        most_common_count = counts.most_common(1)[0][1]
        repetition_ratio = most_common_count / len(words)

        if repetition_ratio > 0.15:
            score -= 10
            issues.append("Unusually repetitive wording")

    score = max(0, min(100, score))

    if score >= 85:
        rating = "High"
    elif score >= 65:
        rating = "Medium"
    else:
        rating = "Low"

    return {
        "score": score,
        "rating": rating,
        "issues": issues,
        "features": features,
        "question_characters": len(question),
        "answer_characters": len(answer),
    }


def main():
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "scoring_type": "Heuristic; not factual accuracy verification",
        "subjects": {},
        "summary": {},
    }

    all_scores = []
    total_examples = 0

    for subject, files in SUBJECTS.items():
        subject_scores = []
        examples = []

        for relative_path in files:
            path = RAW_DIR / relative_path

            if not path.exists():
                continue

            provenance = load_file_provenance(path, relative_path)
            content = path.read_text(encoding="utf-8")
            records = parse_records(content)

            for index, record in enumerate(records, start=1):
                result = score_record(record)
                source_ids = provenance["source_document_ids"]
                source_document_id = (
                    source_ids[index - 1]
                    if source_ids is not None and index <= len(source_ids)
                    else None
                )

                subject_scores.append(result["score"])
                all_scores.append(result["score"])
                total_examples += 1

                examples.append({
                    "file": relative_path,
                    "record": index,
                    "source_document_id": source_document_id,
                    "source_provenance": {
                        "dataset_name": provenance["dataset_name"],
                        "repository": provenance["repository"],
                        "source_revision": provenance["source_revision"],
                        "source_url": provenance["source_url"],
                        "license": provenance["license"],
                        "acquisition_status": provenance["acquisition_status"],
                        "raw_content_bytes": provenance["content_bytes"],
                        "raw_content_sha256": provenance["content_sha256"],
                    },
                    **result,
                })

        average = (
            round(sum(subject_scores) / len(subject_scores), 2)
            if subject_scores else 0
        )

        subject_report = {
            "examples": len(subject_scores),
            "average_score": average,
            "high_quality": sum(s >= 85 for s in subject_scores),
            "medium_quality": sum(65 <= s < 85 for s in subject_scores),
            "low_quality": sum(s < 65 for s in subject_scores),
            "records": examples,
        }

        report["subjects"][subject] = subject_report

    overall_average = (
        round(sum(all_scores) / len(all_scores), 2)
        if all_scores else 0
    )

    report["summary"] = {
        "total_examples": total_examples,
        "average_score": overall_average,
        "high_quality": sum(s >= 85 for s in all_scores),
        "medium_quality": sum(65 <= s < 85 for s in all_scores),
        "low_quality": sum(s < 65 for s in all_scores),
    }

    OUTPUT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=" * 55)
    print("       AGRON 2.0 DATASET QUALITY SCORING")
    print("=" * 55)

    for subject, details in report["subjects"].items():
        print(f"\n{subject.upper()}")
        print("  Examples:", details["examples"])
        print("  Average score:", details["average_score"])
        print("  High:", details["high_quality"])
        print("  Medium:", details["medium_quality"])
        print("  Low:", details["low_quality"])

    print("\nOVERALL")
    print("-" * 55)

    for key, value in report["summary"].items():
        print(f"{key.replace('_', ' ').title()}: {value}")

    print("\nReport saved to:")
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
