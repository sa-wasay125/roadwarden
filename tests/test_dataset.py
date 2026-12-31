"""The published dataset must keep reproducing the published numbers."""
import importlib.util
from pathlib import Path

import pytest

D = Path(__file__).resolve().parents[1] / "dataset"


@pytest.mark.parametrize("who, want", [("roadwarden", (238, 1, 0)), ("naive", (187, 1334, 51))])
def test_published_answers_score_as_reported(who, want):
    spec = importlib.util.spec_from_file_location("dataset_score", D / "score.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    n = m.score(D / "answers" / f"{who}.csv")
    assert tuple(sum(c[k] for c in n.values()) for k in ("tp", "fp", "fn")) == want
