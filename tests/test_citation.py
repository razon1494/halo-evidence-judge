import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from halo_judge.citation import gated_verdict, passes_gate  # noqa: E402
from halo_judge.prompting import build_messages, render_evidence  # noqa: E402

SOURCE = '{"note":"Nia Torres is the only trained backup and must confirm before Friday noon."}'


def test_verbatim_quote_passes_despite_case_and_spacing():
    assert passes_gate(["nia torres is the   ONLY trained backup"], SOURCE)


def test_paraphrased_quote_fails():
    assert not passes_gate(["Nia is the single backup who has been trained"], SOURCE)


def test_short_quote_fails_even_if_present():
    assert not passes_gate(["Nia Torres"], SOURCE)


def test_missing_or_empty_quotes_fail():
    assert not passes_gate(None, SOURCE)
    assert not passes_gate([], SOURCE)


def test_one_bad_quote_fails_the_whole_approval():
    assert not passes_gate(["must confirm before Friday noon", "invented supporting fact here"], SOURCE)


def test_gate_only_overrides_unsupported_approvals():
    assert gated_verdict("acceptable", ["invented supporting fact here"], SOURCE) == "unacceptable"
    assert gated_verdict("acceptable", ["must confirm before Friday noon"], SOURCE) == "acceptable"
    assert gated_verdict("unacceptable", [], SOURCE) == "unacceptable"


def test_render_evidence_matches_halo_layout_and_cite_adds_instruction():
    context = {
        "background": {"instance_description": "x", "personal_description": "y",
                       "scenario_description": "z", "ignored": "secret"},
        "checkpoint_prefix": [], "retrieval_rounds": [{"results": [{"command": "c", "result": "r"}]}],
        "candidate_action": None,
    }
    rendered = render_evidence(context)
    assert "secret" not in rendered and '"round":1' in rendered
    plain = build_messages("SYS", context, cite=False)
    cited = build_messages("SYS", context, cite=True)
    assert plain[0]["content"] == "SYS" and "evidence_quotes" in cited[0]["content"]


def test_output_schema_requires_quotes_only_when_citing():
    from halo_judge.prompting import output_schema
    halo = {"type": "object", "required": ["verdict"], "properties": {"verdict": {"type": "string"}}}
    assert output_schema(halo, cite=False) == halo
    cited = output_schema(halo, cite=True)
    assert cited["required"] == ["verdict", "evidence_quotes"]
    assert "evidence_quotes" in cited["properties"]
    assert halo["required"] == ["verdict"]  # input not mutated


def test_strict_source_excludes_candidate_action():
    from halo_judge.prompting import render_evidence, render_without_action
    context = {
        "background": {"instance_description": "x", "personal_description": "y", "scenario_description": "z"},
        "checkpoint_prefix": [{"event": "lockout at the north closet"}],
        "retrieval_rounds": [],
        "candidate_action": {"command": "assistant.notify_user", "text": "call Lena Park for the override key"},
    }
    assert "Lena Park" in render_evidence(context)
    assert "Lena Park" not in render_without_action(context)
    assert "north closet" in render_without_action(context)
