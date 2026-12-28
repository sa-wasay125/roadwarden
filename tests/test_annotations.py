from pathlib import Path

import pytest
import yaml

from roadwarden.annotations import check_dir, load, validate

EXAMPLE = Path(__file__).resolve().parents[1] / "docs" / "templates" / "annotation_example.yaml"


def test_shipped_example_is_valid():
    labels = load(EXAMPLE)
    assert labels.complete and len(labels.events) == 4
    assert labels.events[2].plate == "TS09EA1234"


@pytest.mark.parametrize("patch,needle", [
    ({"duration_s": -5}, "duration_s"),
    ({"complete": "yes"}, "complete must be"),
    ({"conditions": {"weather": "snowy"}}, "conditions.weather"),
    ({"events": [{"type": "redlight", "t": 1}]}, "type 'redlight'"),
    ({"events": [{"type": "red_light", "t": 999}]}, "after the end"),
    ({"events": [{"type": "red_light", "t": 5, "where": [1.4, 0.2]}]}, "fractions"),
    ({"events": [{"type": "red_light", "t": 5, "plate": "HELLO"}]}, "doesn't look like"),
    ({"events": [{"type": "red_light", "t": 5, "window": [6, 9]}]}, "outside its window"),
    ({"events": [{"type": "speed_reference", "t": 5}]}, "speed_gps_kmh"),
    ({"events": [{"type": "no_helmet", "t": 5, "vehicle": "car"}]}, "motorcycle"),
])
def test_validator_catches_mistakes(patch, needle):
    d = yaml.safe_load(EXAMPLE.read_text())
    d.update(patch)
    errs = validate(d)
    assert any(needle in e for e in errs), errs


def test_bharat_series_plate_accepted():
    d = {"clip": "x.mp4", "duration_s": 10, "complete": True,
         "events": [{"type": "overspeed", "t": 2, "plate": "22 BH 1234 AB"}]}
    assert validate(d) == []


def test_check_dir_and_cli(tmp_path, capsys):
    from roadwarden.cli import main

    (tmp_path / "good.yaml").write_text(EXAMPLE.read_text())
    (tmp_path / "bad.yaml").write_text("clip: b.mp4\nduration_s: 10\ncomplete: true\nevents:\n  - {type: red_light, t: 50}\n")
    n, problems = check_dir(tmp_path)
    assert n == 2 and list(problems) == [tmp_path / "bad.yaml"]
    with pytest.raises(SystemExit):
        main(["check-labels", str(tmp_path)])
    assert "1/2 label files OK" in capsys.readouterr().out
