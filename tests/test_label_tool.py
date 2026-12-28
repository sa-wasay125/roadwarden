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
