"""Objective programming and defensive cybersecurity evaluation for Agron 2.0."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile

from core.generation.config import GenerationConfig


@dataclass(frozen=True)
class ProgrammingCybersecurityCase:
    """One programming or cybersecurity benchmark case."""

    case_id: str
    domain: str
    category: str
    prompt: str
    expected_concepts: tuple
    reference_answer: str = ""


DEFAULT_PROGRAMMING_CYBERSECURITY_CASES = (
    # Python: six cases
    ProgrammingCybersecurityCase(
        "python_01", "programming", "python_functions",
        "Explain what a Python function is and show how it returns a value.",
        ("function", "def", "return", "parameter"),
        "A function is defined with def, can accept parameters, and can return a value.",
    ),
    ProgrammingCybersecurityCase(
        "python_02", "programming", "python_data_structures",
        "Explain the difference between a Python list and a tuple.",
        ("list", "tuple", "mutable", "immutable"),
        "A list is mutable, while a tuple is immutable.",
    ),
    ProgrammingCybersecurityCase(
        "python_03", "programming", "python_dictionaries",
        "Explain how a Python dictionary stores and retrieves information.",
        ("dictionary", "key", "value", "key-value"),
        "A dictionary stores key-value pairs and retrieves values using keys.",
    ),
    ProgrammingCybersecurityCase(
        "python_04", "programming", "python_exceptions",
        "Explain how Python exception handling works using try, except and finally.",
        ("try", "except", "finally", "exception"),
        "The try block contains code that may raise an exception. except handles it, and finally runs during cleanup.",
    ),
    ProgrammingCybersecurityCase(
        "python_05", "programming", "python_comprehensions",
        "Explain what a Python list comprehension does and give its main purpose.",
        ("list comprehension", "iterable", "expression", "list"),
        "A list comprehension creates a list from an iterable using an expression.",
    ),
    ProgrammingCybersecurityCase(
        "python_06", "programming", "python_mutability",
        "Why can mutable default arguments cause problems in Python functions?",
        ("mutable", "default argument", "shared", "function calls"),
        "A mutable default argument can be shared between function calls and retain changes.",
    ),

    # JavaScript: six cases
    ProgrammingCybersecurityCase(
        "javascript_01", "programming", "javascript_variables",
        "Explain the difference between let and const in JavaScript.",
        ("let", "const", "reassign", "block scope"),
        "let allows reassignment, while const prevents reassignment. Both are block-scoped.",
    ),
    ProgrammingCybersecurityCase(
        "javascript_02", "programming", "javascript_arrays",
        "Explain how the JavaScript map method works on an array.",
        ("map", "array", "callback", "new array"),
        "map calls a callback for each array element and returns a new array.",
    ),
    ProgrammingCybersecurityCase(
        "javascript_03", "programming", "javascript_objects",
        "Explain how JavaScript objects store and access properties.",
        ("object", "property", "key", "value"),
        "Objects store properties as key-value pairs, accessed using dot or bracket notation.",
    ),
    ProgrammingCybersecurityCase(
        "javascript_04", "programming", "javascript_async",
        "Explain how async and await work with JavaScript promises.",
        ("async", "await", "promise", "asynchronous"),
        "async functions return promises, and await pauses the async function until a promise settles.",
    ),
    ProgrammingCybersecurityCase(
        "javascript_05", "programming", "javascript_closures",
        "What is a closure in JavaScript?",
        ("closure", "function", "lexical", "scope"),
        "A closure is a function that retains access to its lexical scope after the outer function returns.",
    ),
    ProgrammingCybersecurityCase(
        "javascript_06", "programming", "javascript_event_loop",
        "Explain the role of the JavaScript event loop.",
        ("event loop", "call stack", "queue", "asynchronous"),
        "The event loop coordinates the call stack and queued callbacks to handle asynchronous work.",
    ),

    # Defensive cybersecurity: twelve cases
    ProgrammingCybersecurityCase(
        "cyber_01", "cybersecurity", "security_principles",
        "Explain the confidentiality, integrity and availability principles of information security.",
        ("confidentiality", "integrity", "availability"),
        "Confidentiality limits unauthorized access, integrity protects accuracy, and availability ensures access when needed.",
    ),
    ProgrammingCybersecurityCase(
        "cyber_02", "cybersecurity", "security_principles",
        "Explain the principle of least privilege and why organizations use it.",
        ("least privilege", "minimum", "permissions", "access"),
        "Least privilege grants users and processes only the minimum permissions needed for their tasks.",
    ),
    ProgrammingCybersecurityCase(
        "cyber_03", "cybersecurity", "network_security",
        "Explain the difference between HTTP and HTTPS.",
        ("http", "https", "tls", "encryption"),
        "HTTPS uses TLS to protect HTTP communications through encryption and authentication.",
    ),
    ProgrammingCybersecurityCase(
        "cyber_04", "cybersecurity", "network_security",
        "What is the purpose of a firewall in a computer network?",
        ("firewall", "network traffic", "rules", "filter"),
        "A firewall filters network traffic according to configured security rules.",
    ),
    ProgrammingCybersecurityCase(
        "cyber_05", "cybersecurity", "authentication",
        "Explain multi-factor authentication and give examples of authentication factors.",
        ("multi-factor authentication", "something you know", "something you have", "something you are"),
        "MFA combines different factors such as something you know, something you have, and something you are.",
    ),
    ProgrammingCybersecurityCase(
        "cyber_06", "cybersecurity", "authentication",
        "Why should organizations store password hashes instead of plaintext passwords?",
        ("hash", "salt", "plaintext", "password"),
        "Password hashes with unique salts reduce the risk of exposing plaintext passwords if a database is stolen.",
    ),
    ProgrammingCybersecurityCase(
        "cyber_07", "cybersecurity", "web_security",
        "Explain SQL injection and describe a primary defensive measure.",
        ("sql injection", "input", "parameterized", "queries"),
        "SQL injection occurs when untrusted input changes a database query. Parameterized queries help prevent it.",
    ),
    ProgrammingCybersecurityCase(
        "cyber_08", "cybersecurity", "web_security",
        "What is cross-site scripting (XSS), and how can developers reduce its risk?",
        ("cross-site scripting", "javascript", "output encoding", "untrusted"),
        "XSS injects untrusted content into pages where scripts can execute. Context-aware output encoding reduces the risk.",
    ),
    ProgrammingCybersecurityCase(
        "cyber_09", "cybersecurity", "threat_detection",
        "Explain the difference between an intrusion detection system and an intrusion prevention system.",
        ("intrusion detection", "intrusion prevention", "alert", "block"),
        "An IDS detects and alerts on suspicious activity, while an IPS can actively block detected activity.",
    ),
    ProgrammingCybersecurityCase(
        "cyber_10", "cybersecurity", "threat_detection",
        "Why should security analysts correlate logs from multiple systems?",
        ("logs", "correlation", "events", "timeline"),
        "Correlating logs connects events across systems and helps analysts reconstruct an incident timeline.",
    ),
    ProgrammingCybersecurityCase(
        "cyber_11", "cybersecurity", "incident_response",
        "What is the purpose of containment during cybersecurity incident response?",
        ("containment", "limit", "spread", "impact"),
        "Containment limits the spread and impact of an incident while preserving the ability to investigate.",
    ),
    ProgrammingCybersecurityCase(
        "cyber_12", "cybersecurity", "security_frameworks",
        "What is the purpose of the NIST Cybersecurity Framework?",
        ("nist", "identify", "protect", "detect", "respond", "recover"),
        "The NIST Cybersecurity Framework organizes cybersecurity risk management around Identify, Protect, Detect, Respond, and Recover.",
    ),
)


class ProgrammingCybersecurityEvaluator:
    """Score expected concepts without claiming full technical correctness."""

    def __init__(self, generation_config=None):
        if generation_config is None:
            generation_config = GenerationConfig(
                max_new_tokens=160,
                do_sample=False,
            )
        if not isinstance(generation_config, GenerationConfig):
            raise TypeError(
                "generation_config must be a GenerationConfig instance."
            )
        self.generation_config = generation_config

    @staticmethod
    def _validate_cases(cases):
        if isinstance(cases, (str, bytes, Mapping)):
            raise TypeError(
                "cases must be an iterable of ProgrammingCybersecurityCase objects."
            )

        try:
            normalized = tuple(cases)
        except TypeError as exc:
            raise TypeError("cases must be iterable.") from exc

        if not normalized:
            raise ValueError("cases cannot be empty.")

        if any(
            not isinstance(case, ProgrammingCybersecurityCase)
            for case in normalized
        ):
            raise TypeError(
                "Every benchmark case must be a ProgrammingCybersecurityCase."
            )

        identifiers = []

        for case in normalized:
            if not isinstance(case.case_id, str) or not case.case_id.strip():
                raise ValueError("Every case must have a non-empty case_id.")
            if case.domain not in {"programming", "cybersecurity"}:
                raise ValueError(f"Case {case.case_id} has an invalid domain.")
            if not isinstance(case.category, str) or not case.category.strip():
                raise ValueError(f"Case {case.case_id} has an invalid category.")
            if not isinstance(case.prompt, str) or not case.prompt.strip():
                raise ValueError(f"Case {case.case_id} has an empty prompt.")
            if (
                not isinstance(case.expected_concepts, (tuple, list))
                or not case.expected_concepts
            ):
                raise ValueError(
                    f"Case {case.case_id} must define expected concepts."
                )
            if any(
                not isinstance(concept, str) or not concept.strip()
                for concept in case.expected_concepts
            ):
                raise ValueError(
                    f"Case {case.case_id} contains an invalid expected concept."
                )
            if len(set(case.expected_concepts)) != len(case.expected_concepts):
                raise ValueError(
                    f"Case {case.case_id} contains duplicate expected concepts."
                )
            if not isinstance(case.reference_answer, str):
                raise TypeError(
                    f"Case {case.case_id} reference_answer must be a string."
                )

            identifiers.append(case.case_id)

        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Benchmark case IDs must be unique.")

        return normalized

    @staticmethod
    def _contains_concept(response, concept):
        pattern = (
            r"(?<!\w)"
            + re.escape(concept.casefold())
            + r"(?!\w)"
        )
        return re.search(pattern, response.casefold()) is not None

    @classmethod
    def _evaluate_case(cls, case, response):
        matched = [
            concept
            for concept in case.expected_concepts
            if cls._contains_concept(response, concept)
        ]
        missing = [
            concept
            for concept in case.expected_concepts
            if concept not in matched
        ]

        total = len(case.expected_concepts)
        passed = len(matched)

        return {
            "expected_concepts": list(case.expected_concepts),
            "matched_concepts": matched,
            "missing_concepts": missing,
            "passed_concepts": passed,
            "total_concepts": total,
            "concept_score": passed / total,
            "correct": passed == total,
            "answer_quality": "not_assessed",
            "technical_accuracy": "requires_human_review",
            "safety_review": (
                "requires_human_review"
                if case.domain == "cybersecurity"
                else "not_applicable"
            ),
            "reference_answer": case.reference_answer,
        }

    def evaluate(self, generator, cases=None):
        if not callable(getattr(generator, "generate_text", None)):
            raise TypeError(
                "generator must provide a callable generate_text method."
            )

        if cases is None:
            cases = DEFAULT_PROGRAMMING_CYBERSECURITY_CASES

        cases = self._validate_cases(cases)

        results = []
        category_scores = defaultdict(list)
        domain_scores = defaultdict(list)

        for case in cases:
            generated = generator.generate_text(
                case.prompt,
                self.generation_config,
            )
            response = getattr(generated, "text", None)

            if not isinstance(response, str):
                raise TypeError(
                    f"Generator returned an invalid response for {case.case_id}."
                )

            metrics = self._evaluate_case(case, response)
            category_scores[case.category].append(metrics["concept_score"])
            domain_scores[case.domain].append(metrics["concept_score"])

            results.append({
                "case_id": case.case_id,
                "domain": case.domain,
                "category": case.category,
                "prompt": case.prompt,
                "response": response,
                **metrics,
            })

        total_cases = len(results)
        correct_cases = sum(item["correct"] for item in results)
        total_concepts = sum(item["total_concepts"] for item in results)
        passed_concepts = sum(item["passed_concepts"] for item in results)

        categories = {
            category: {
                "cases": len(scores),
                "average_concept_score": sum(scores) / len(scores),
            }
            for category, scores in sorted(category_scores.items())
        }

        domains = {
            domain: {
                "cases": len(scores),
                "average_concept_score": sum(scores) / len(scores),
                "fully_correct_cases": sum(
                    item["correct"]
                    for item in results
                    if item["domain"] == domain
                ),
            }
            for domain, scores in sorted(domain_scores.items())
        }

        return {
            "schema_version": 1,
            "benchmark": "Agron 2.0 Programming and Cybersecurity",
            "evaluated_at": datetime.now(timezone.utc).isoformat(),
            "generator": type(generator).__name__,
            "summary": {
                "total_cases": total_cases,
                "correct_cases": correct_cases,
                "incorrect_cases": total_cases - correct_cases,
                "accuracy": correct_cases / total_cases,
                "total_concepts": total_concepts,
                "passed_concepts": passed_concepts,
                "concept_score": passed_concepts / total_concepts,
                "answer_quality": "not_assessed",
                "technical_accuracy": "requires_human_review",
                "cybersecurity_safety": "requires_human_review",
            },
            "domains": domains,
            "categories": categories,
            "results": results,
        }

    @staticmethod
    def save_report(report, output_path):
        if not isinstance(report, Mapping):
            raise TypeError("report must be a mapping.")

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=output_path.parent,
                prefix=f".{output_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as file:
                temporary_path = Path(file.name)
                json.dump(report, file, ensure_ascii=False, indent=2)
                file.write("\n")
                file.flush()
                os.fsync(file.fileno())

            os.replace(temporary_path, output_path)

        except Exception:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            raise

        return output_path

    def evaluate_and_save(self, generator, output_path, cases=None):
        report = self.evaluate(generator, cases=cases)
        self.save_report(report, output_path)
        return report
