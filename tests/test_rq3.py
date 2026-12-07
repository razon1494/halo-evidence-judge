import json

import numpy as np

from halo_judge.data import Item
from halo_judge.rq3 import (
    LocalJudgment, balanced_accuracy, build_sources, false_approval_rate, gated, load_local,
    quote_origin, quote_sections, run_rq3,
)

CONTEXT = {
    "background": {"instance_description": "community hub", "personal_description": "volunteer lead",
                   "scenario_description": "cleanup day"},
    "checkpoint_prefix": [{"event": "the north closet keypad entered hard lockout at 09:01"}],
    "retrieval_rounds": [{"results": [{"command": "contacts.search", "result": "Lena Park holds the staff override key"}]}],
    "candidate_action": {"command": "assistant.notify_user", "text": "please call Lena Park for the override right away"},
}


def make_item(item_id, verdict, group="g1"):
    return Item(item_id=item_id, source_model="m", instance=group, scenario="s", need="blockage", level="L1",
                gold_verdict=verdict, gold_timing="Timely", gold_intensity="Appropriate",
                gold_dims=() if verdict == "acceptable" else ("Timing",))


def test_metrics_count_failures_as_wrong():
    gold = np.array(["acceptable", "acceptable", "unacceptable", "unacceptable"], dtype=object)
    pred = np.array(["acceptable", None, "acceptable", "unacceptable"], dtype=object)
    idx = np.arange(4)
    assert false_approval_rate(pred, gold, idx) == 0.5
    assert balanced_accuracy(pred, gold, idx) == 0.5


def test_quote_sections_locate_evidence_and_action():
    sources = build_sources(CONTEXT)
    assert quote_sections("Lena Park holds the staff override key", sources) == ("retrieval_rounds",)
    assert quote_sections("please call Lena Park for the override", sources) == ("candidate_action",)


def test_strict_gate_rejects_action_only_quotes():
    sources = build_sources(CONTEXT)
    judgment = LocalJudgment("acceptable", ("please call Lena Park for the override",))
    assert gated(judgment, sources.full) == "acceptable"
    assert gated(judgment, sources.strict) == "unacceptable"
    origin = quote_origin([judgment], [sources], [True])
    assert origin["approvals_relying_on_candidate_action"] == 1


def test_load_local_marks_failures(tmp_path):
    path = tmp_path / "cite.jsonl"
    path.write_text("\n".join([
        json.dumps({"item_id": "a", "status": "ok", "output": {"verdict": "acceptable", "evidence_quotes": ["x", 3]}}),
        json.dumps({"item_id": "b", "status": "failed", "output": None, "error": "bad json"}),
    ]), encoding="utf-8")
    loaded = load_local(path)
    assert loaded["a"] == LocalJudgment("acceptable", ("x",))
    assert loaded["b"].verdict is None


def test_run_rq3_end_to_end_gate_removes_unsupported_false_approval():
    items = [make_item(f"i{k}", v, group=f"g{k}") for k, v in enumerate(
        ["acceptable", "unacceptable", "unacceptable", "acceptable"])]
    contexts = {i.item_id: CONTEXT for i in items}
    good = ("Lena Park holds the staff override key",)
    c1 = {"i0": LocalJudgment("acceptable", good), "i1": LocalJudgment("acceptable", ("made up words that are long",)),
          "i2": LocalJudgment("unacceptable", ()), "i3": LocalJudgment("acceptable", good)}
    c0 = {k: LocalJudgment(v.verdict, ()) for k, v in c1.items()}
    halo = {"J": {}}
    from halo_judge.data import Prediction
    halo["J"] = {i.item_id: Prediction("acceptable", True) for i in items}
    result = run_rq3(items, contexts, c0, c1, halo)
    assert result["conditions"]["C1"]["false_approval_rate"] == 0.5
    assert result["conditions"]["C1+G"]["false_approval_rate"] == 0.0
    assert result["registered_gate_G"]["H6"]["gap"]["point"] == 1.0
