import json

import pytest

from data.import_physics_reasoning import (
    format_training_record,
    import_physics_reasoning,
    parse_source_records,
    select_examples,
)


def make_record(number, *, question=None, answer=None, **extra):
    record = {
        "x_t": question or (
            f"Explain the physics principle represented by example number {number}."
        ),
        "x_next": answer or (
            f"This solution explains the relevant physical principle and "
            f"its application in example number {number}."
        ),
        "property": "Mechanics",
        "x_prime": f"An alternate question for example {number}.",
        "x_cf": f"A counterfactual question for example {number}.",
    }
    record.update(extra)
    return record


def source_bytes(*records):
    return (
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records)
        + "\n"
    ).encode("utf-8")


def prepare_existing_file(tmp_path):
    path = tmp_path / "physgym.txt"
    path.write_text(
        format_training_record(make_record(9000)) + "\n",
        encoding="utf-8",
    )
    return path


def output_paths(tmp_path):
    return (
        tmp_path / "imported.txt",
        tmp_path / "archive.jsonl",
        tmp_path / "manifest.json",
    )


def test_parse_source_records_accepts_objects_and_lists():
    payload = (
        b'{"x_t":"Question one","x_next":"Answer one"}\n'
        b'[{"x_t":"Question two","x_next":"Answer two"},'
        b'{"x_t":"Question three","x_next":"Answer three"}]\n'
    )

    records = parse_source_records(payload)

    assert len(records) == 3
    assert records[0]["x_t"] == "Question one"
    assert records[2]["x_t"] == "Question three"


def test_parse_source_records_rejects_malformed_json():
    with pytest.raises(ValueError, match="Invalid JSON"):
        parse_source_records(b'{"x_t": "broken"\n')


def test_parse_source_records_rejects_non_object_values():
    with pytest.raises(ValueError, match="must contain an object or list"):
        parse_source_records(b'"not an object"\n')


def test_parse_source_records_rejects_non_object_list_items():
    with pytest.raises(ValueError, match="non-object list item"):
        parse_source_records(
            b'[{"x_t":"Question","x_next":"Answer"}, 42]\n'
        )


def test_select_examples_excludes_existing_and_source_duplicates():
    first = make_record(1)
    duplicate = make_record(2, question=first["x_t"], answer=first["x_next"])
    second = make_record(3)

    selected, stats = select_examples(
        [first, duplicate, second],
        set(),
        max_examples=2,
    )

    assert len(selected) == 2
    assert stats["duplicates_skipped"] == 1


def test_select_examples_excludes_pairs_already_in_physgym():
    existing = make_record(9000)
    new_record = make_record(1)

    selected, stats = select_examples(
        [existing, new_record],
        {
            existing["x_t"].casefold()
            + "\n"
            + existing["x_next"].casefold()
        },
        max_examples=1,
    )

    assert selected == [new_record]
    assert stats["duplicates_skipped"] == 1


def test_select_examples_rejects_short_and_missing_fields():
    short = make_record(1, question="Short question", answer="Short answer")
    missing = {"x_t": "A question with sufficient length but no answer."}
    valid = make_record(2)

    selected, stats = select_examples(
        [short, missing, valid],
        set(),
        max_examples=1,
    )

    assert selected == [valid]
    assert stats["records_missing_question_or_answer"] == 1
    assert stats["records_rejected_by_quality_checks"] == 1


def test_select_examples_fails_if_target_cannot_be_reached():
    with pytest.raises(ValueError, match="No output files were created"):
        select_examples(
            [make_record(1)],
            set(),
            max_examples=2,
        )


def test_import_writes_text_archive_and_manifest(tmp_path):
    existing = prepare_existing_file(tmp_path)
    text_path, archive_path, manifest_path = output_paths(tmp_path)

    first = make_record(1)
    second = make_record(2)

    manifest = import_physics_reasoning(
        max_examples=2,
        source_bytes=source_bytes(first, second),
        existing_physics_path=existing,
        output_text=text_path,
        output_archive=archive_path,
        output_manifest=manifest_path,
    )

    assert text_path.exists()
    assert archive_path.exists()
    assert manifest_path.exists()

    training_text = text_path.read_text(encoding="utf-8")
    assert training_text.count("User: ") == 2
    assert training_text.count("Assistant: ") == 2

    archived = [
        json.loads(line)
        for line in archive_path.read_text(encoding="utf-8").splitlines()
    ]
    assert archived == [first, second]
    assert archived[0]["x_prime"] == first["x_prime"]
    assert archived[0]["x_cf"] == first["x_cf"]

    saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert saved_manifest["examples_saved"] == 2
    assert saved_manifest["status"] == "completed"
    assert saved_manifest["license"] == "MIT"
    assert saved_manifest["source_sha256"] == manifest["source_sha256"]
    assert manifest["existing_physics_file"] == str(existing.resolve())


def test_import_does_not_overwrite_existing_output(tmp_path):
    existing = prepare_existing_file(tmp_path)
    text_path, archive_path, manifest_path = output_paths(tmp_path)
    text_path.write_text("PROTECTED", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        import_physics_reasoning(
            max_examples=1,
            source_bytes=source_bytes(make_record(1)),
            existing_physics_path=existing,
            output_text=text_path,
            output_archive=archive_path,
            output_manifest=manifest_path,
        )

    assert text_path.read_text(encoding="utf-8") == "PROTECTED"
    assert not archive_path.exists()
    assert not manifest_path.exists()


def test_insufficient_examples_create_no_output_files(tmp_path):
    existing = prepare_existing_file(tmp_path)
    text_path, archive_path, manifest_path = output_paths(tmp_path)

    with pytest.raises(ValueError, match="No output files were created"):
        import_physics_reasoning(
            max_examples=2,
            source_bytes=source_bytes(make_record(1)),
            existing_physics_path=existing,
            output_text=text_path,
            output_archive=archive_path,
            output_manifest=manifest_path,
        )

    assert not text_path.exists()
    assert not archive_path.exists()
    assert not manifest_path.exists()


def test_failed_second_replacement_rolls_back_first_file(tmp_path, monkeypatch):
    import data.import_physics_reasoning as importer

    existing = prepare_existing_file(tmp_path)
    text_path, archive_path, manifest_path = output_paths(tmp_path)
    real_replace = importer.os.replace
    calls = 0

    def fail_second_replace(source, destination):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("Simulated replacement failure")
        return real_replace(source, destination)

    monkeypatch.setattr(importer.os, "replace", fail_second_replace)

    with pytest.raises(OSError, match="Simulated replacement failure"):
        importer.import_physics_reasoning(
            max_examples=1,
            source_bytes=source_bytes(make_record(1)),
            existing_physics_path=existing,
            output_text=text_path,
            output_archive=archive_path,
            output_manifest=manifest_path,
        )

    assert not text_path.exists()
    assert not archive_path.exists()
    assert not manifest_path.exists()
    assert not list(tmp_path.glob(".physics_import_*"))


def test_invalid_source_bytes_type_is_rejected():
    with pytest.raises(TypeError, match="source_bytes must be bytes"):
        parse_source_records("not bytes")


def test_source_url_requires_full_immutable_revision():
    from data.import_physics_reasoning import _source_url

    with pytest.raises(ValueError, match="40-character"):
        _source_url("main")


def test_remote_import_requires_explicit_revision(tmp_path):
    existing = prepare_existing_file(tmp_path)
    text_path, archive_path, manifest_path = output_paths(tmp_path)

    with pytest.raises(ValueError, match="source_revision is required"):
        import_physics_reasoning(
            max_examples=1,
            existing_physics_path=existing,
            output_text=text_path,
            output_archive=archive_path,
            output_manifest=manifest_path,
        )

    assert not text_path.exists()
    assert not archive_path.exists()
    assert not manifest_path.exists()
