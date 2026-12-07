import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "build_concepts.py"
spec = importlib.util.spec_from_file_location("build_concepts", SCRIPT)
build_concepts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_concepts)

HEADER = "concept_id\tconcept_name\tdomain_id\tvocabulary_id\tconcept_class_id\tstandard_concept\tconcept_code\tvalid_start_date\tvalid_end_date\tinvalid_reason\n"


def _concept_row(concept_id, name):
    return f"{concept_id}\t{name}\tMeasurement\tLOINC\tLab Test\tS\tX{concept_id}\t19700101\t20991231\t\n"


def _write_concepts(path, rows):
    path.write_text(HEADER + "".join(_concept_row(i, n) for i, n in rows))
    return path


def test_collects_every_kind_of_concept_id_key_but_not_other_integers():
    config = {
        "seed": 42,
        "person": {
            "n_people": 5000,
            "genders": [{"concept_id": 8507, "p": 0.5}],
            "races": [{"concept_id": 8527, "p": 1.0}],
        },
        "measurement": {
            "items": [
                {
                    "concept_id": 745511,
                    "unit_concept_id": 8845,
                    "threshold": {"value": 1, "above_concept_id": 4328749, "below_concept_id": 4267416},
                }
            ]
        },
        "death": {"death_type_concept_id": 32519, "causes": [{"concept_id": 4182210, "p": 1.0}]},
        "location": {"items": [{"location_id": 1, "country_concept_id": 4330442}]},
    }

    assert build_concepts.collect_concept_ids(config) == {
        8507, 8527, 745511, 8845, 4328749, 4267416, 32519, 4182210, 4330442,
    }


def test_null_concept_ids_are_ignored():
    assert build_concepts.collect_concept_ids({"items": [{"concept_id": 1, "below_concept_id": None}]}) == {1}


def test_build_writes_only_referenced_rows_and_reports_missing(tmp_path):
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "a.yaml").write_text("condition:\n  items:\n    - concept_id: 2\n      p: 0.5\n")
    (configs / "b.yaml").write_text("measurement:\n  items:\n    - concept_id: 3\n      unit_concept_id: 99\n")
    source = _write_concepts(tmp_path / "source.csv", [(1, "unused"), (2, "two"), (3, "three")])
    out = tmp_path / "CONCEPT.csv"

    missing = build_concepts.build(sorted(configs.glob("*.yaml")), [source], out)

    assert out.read_text() == HEADER + _concept_row(2, "two") + _concept_row(3, "three")
    assert missing == {"b.yaml": [99]}


def test_later_sources_override_earlier_ones(tmp_path):
    config = tmp_path / "a.yaml"
    config.write_text("condition:\n  items:\n    - concept_id: 7\n")
    old = _write_concepts(tmp_path / "old.csv", [(7, "old name")])
    new = _write_concepts(tmp_path / "new.csv", [(7, "new name")])
    out = tmp_path / "CONCEPT.csv"

    build_concepts.build([config], [old, new], out)

    assert out.read_text() == HEADER + _concept_row(7, "new name")


def test_sources_with_different_headers_are_rejected(tmp_path):
    config = tmp_path / "a.yaml"
    config.write_text("condition:\n  items:\n    - concept_id: 7\n")
    good = _write_concepts(tmp_path / "good.csv", [(7, "x")])
    bad = tmp_path / "bad.csv"
    bad.write_text("concept_id\tconcept_name\n7\tx\n")

    with pytest.raises(ValueError):
        build_concepts.build([config], [good, bad], tmp_path / "CONCEPT.csv")
