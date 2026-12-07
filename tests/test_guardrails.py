import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import pytest
from jsonschema import ValidationError, validate
from sonar.schema import SCHEMA, quote_grounded
from sonar import sinks, extract

def test_quote_grounding_accepts_verbatim_ignoring_punctuation():
    assert quote_grounded("the app freezes", "Honestly, the app freezes every time.")
def test_quote_grounding_rejects_invented_quote():
    assert not quote_grounded("it crashes constantly", "the app freezes every time")
def test_schema_rejects_unknown_theme():
    bad = dict(theme="billing", sentiment="neutral", severity=2, feature_request=False, quote="abc", summary="x")
    with pytest.raises(ValidationError): validate(bad, SCHEMA)
def test_extract_flags_ungrounded_quote(monkeypatch):
    monkeypatch.setattr(extract, "rules", lambda user_text, **k: dict(theme="pricing", sentiment="neutral", severity=2, feature_request=False, quote="invented words here", summary="x"))
    r = extract.extract("rules", "", "t", "real user text", {})
    assert r["needs_review"] is True and r["quote_grounded"] is False
def test_sinks_default_is_dry_run():
    res = [dict(clip="c", signal=dict(theme="pricing", sentiment="negative", severity=4, feature_request=False, quote="q", summary="s"))]
    assert sinks.run(res)[0]["variables"]["i"]["priority"] == 2
