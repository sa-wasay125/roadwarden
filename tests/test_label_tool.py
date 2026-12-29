"""The browser labelling tool must apply the same rules as roadwarden.annotations."""
import json
import re
from pathlib import Path

from roadwarden.annotations import EVENT_TYPES, PLATE_RE, VEHICLES

PAGE = Path(__file__).resolve().parents[1] / "roadwarden" / "tools" / "label_tool.html"
HTML = PAGE.read_text()


def _js_list(name):
    m = re.search(rf"const {name} = (\[.*?\]);", HTML)
    assert m, name
    return json.loads(m.group(1))


def test_event_types_and_vehicles_match():
    assert set(_js_list("EVENT_TYPES")) == EVENT_TYPES
    assert set(_js_list("VEHICLES")) == VEHICLES


def test_plate_pattern_matches():
    m = re.search(r"const PLATE_RE = /(.*?)/;", HTML)
    assert m and m.group(1) == PLATE_RE.pattern


def test_page_is_offline_only():
    # no network fetches: the footage contains personal data
    assert "https://" not in HTML and "http://" not in HTML
    assert "default-src 'none'" in HTML


def test_cli_prints_location(capsys):
    from roadwarden.cli import main

    main(["label", "--no-browser"])
    assert "label_tool.html" in capsys.readouterr().out


def test_tool_state_codes_match_python():
    from roadwarden.plates import STATE_CODES

    m = re.search(r'const STATE_CODES = new Set\("(.*?)"\.split', HTML)
    assert m and set(m.group(1).split()) == set(STATE_CODES)


def test_validator_rejects_impossible_plates_with_a_reason():
    from roadwarden.annotations import validate

    base = {"clip": "c.mp4", "events": []}
    for plate, ok in [("TS09EA1234", True), ("22BH1234AB", True), ("XX12AB1234", False),
                      ("MH12OB1234", False), ("MH00AB1234", False)]:
        d = dict(base, events=[{"type": "red_light", "t": 1.0, "plate": plate}])
        errs = [e for e in validate(d) if "plate" in e]
        assert (not errs) == ok, (plate, errs)
