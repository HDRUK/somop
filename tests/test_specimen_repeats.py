import pandas as pd
import pytest
from pydantic import ValidationError

from somop.config import Config
from somop.generate import generate


def _config(tmp_path, specimen):
    return {
        "seed": 7,
        "out_dir": str(tmp_path),
        "person": {"n_people": 500},
        "condition": {"enabled": False},
        "location": {"enabled": False},
        "death": {"enabled": False},
        "specimen": specimen,
    }


def _specimens(tmp_path):
    return pd.read_csv(tmp_path / "SPECIMEN.csv", sep="\t")


def test_without_a_range_each_selection_writes_one_specimen(tmp_path):
    generate(_config(tmp_path, {"items": [{"concept_id": 4001225, "p": 1.0}]}))

    assert len(_specimens(tmp_path)) == 500


def test_each_concept_uses_its_own_range(tmp_path):
    generate(
        _config(
            tmp_path,
            {
                "items": [
                    {"concept_id": 4001225, "p": 1.0},
                    {"concept_id": 4332531, "p": 1.0, "min_per_person": 10, "max_per_person": 20},
                ]
            },
        )
    )

    specimens = _specimens(tmp_path)
    rows_per_concept = specimens.groupby("specimen_concept_id").size()

    assert rows_per_concept[4001225] == 500
    assert 500 * 10 <= rows_per_concept[4332531] <= 500 * 20
    assert specimens["specimen_id"].is_unique
    repeated = specimens[specimens["specimen_concept_id"] == 4332531]
    assert repeated.groupby("person_id")["specimen_date"].nunique().max() > 1


def test_max_per_person_below_min_is_rejected():
    with pytest.raises(ValidationError):
        Config(specimen={"items": [{"concept_id": 1, "p": 0.5, "min_per_person": 5, "max_per_person": 2}]})
