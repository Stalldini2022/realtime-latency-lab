import json

import pytest

from rtlab import gate, stats
from rtlab import tracing as tr
from rtlab.chunking import phrases
from rtlab.cli import main


# ------------------------------------------------------------------ tracing
def fake_clock(values):
    it = iter(values)
    return lambda: next(it)


def test_mark_is_first_write_wins_and_offsets_are_ms():
    t = tr.TurnTrace("r", "t", _clock=fake_clock([0, 120_000_000, 999]))
    t.mark(tr.VAD_END)
    t.mark(tr.STT_FINAL)
    assert t.mark(tr.STT_FINAL) is False  # second call ignored, clock not consumed
    assert t.ms_since(tr.STT_FINAL) == 120.0


def test_stage_durations_skip_missing_marks():
    t = tr.TurnTrace("r", "t")
    for name, ms in [(tr.VAD_END, 0), (tr.STT_FINAL, 100), (tr.LLM_FIRST_TOKEN, 250), (tr.TTS_FIRST_AUDIO, 300), (tr.FIRST_OUTPUT, 310)]:
        t.mark(name, ms * 1_000_000)
    assert t.stage_durations_ms() == {"stt": 100, "llm_ttft": 150, "tts_ttfa": 50, "output": 10}
    assert t.ttfo_ms == 310


def test_jsonl_roundtrip(tmp_path):
    tracer = tr.Tracer(run_id="abc")
    t = tracer.new_turn(clip_id="c1", config="v1")
    t.mark(tr.VAD_END, 0)
    t.mark(tr.FIRST_OUTPUT, 5_000_000)
    p = tracer.write_jsonl(tmp_path / "x.jsonl")
    [back] = tr.read_jsonl([p])
    assert back.ttfo_ms == 5.0 and back.clip_id == "c1" and back.meta["config"] == "v1"


# -------------------------------------------------------------------- stats
def test_percentile_matches_numpy_linear():
    xs = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert stats.percentile(xs, 50) == 5.5
    assert stats.percentile(xs, 95) == pytest.approx(9.55)
    assert stats.percentile(xs, 0) == 1 and stats.percentile(xs, 100) == 10
    assert stats.percentile([7], 99) == 7


def test_bootstrap_ci_contains_point_estimate():
    xs = list(range(100))
    lo, hi = stats.bootstrap_ci(xs, 50)
    assert lo <= stats.percentile(xs, 50) <= hi


# --------------------------------------------------------------------- gate
def summ(runs, p95s):
    import statistics as st
    return {"runs": runs, "ttfo_p95_across_runs_ms": {"median": st.median(p95s), "stdev": st.stdev(p95s) if len(p95s) > 1 else None}}


def test_gate_passes_within_noise_and_fails_beyond():
    base = summ(5, [400, 405, 410, 395, 402])
    assert gate.check(base, summ(5, [410, 412, 415, 408, 411])).passed
    assert not gate.check(base, summ(5, [480, 490, 485, 470, 500])).passed


def test_gate_refuses_single_run():
    with pytest.raises(gate.GateError):
        gate.check(summ(1, [400]), summ(5, [400] * 5))


# ----------------------------------------------------------------- chunking
async def agen(items):
    for i in items:
        yield i


def collect(policy, toks, min_chars=1):
    import asyncio

    async def go():
        return [p async for p in phrases(agen(toks), policy, min_chars)]
    return asyncio.run(go())


def test_chunking_policies():
    toks = ["Hi", " there,", " friend.", " Pi is", " 3.14", " roughly.", " Bye"]
    assert collect("full", toks) == ["Hi there, friend. Pi is 3.14 roughly. Bye"]
    assert collect("sentence", toks) == ["Hi there, friend.", "Pi is 3.14 roughly.", "Bye"]
    assert collect("clause", toks) == ["Hi there,", "friend.", "Pi is 3.14 roughly.", "Bye"]


# -------------------------------------------------------------- CLI smoke
def test_dryrun_report_and_gate_end_to_end(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    assert main(["dryrun", "--config", "v2", "--runs", "3", "--time-scale", "0.1", "--out", str(a)]) == 0
    assert main(["dryrun", "--config", "v2", "--runs", "3", "--seed", "1", "--time-scale", "0.1", "--out", str(b)]) == 0
    s = json.loads((a / "summary.json").read_text())
    assert s["runs"] == 3 and s["meta"]["synthetic"] is True
    assert s["interrupt_reaction_ms"]["n"] == 3
    out = capsys.readouterr().out
    assert "SYNTHETIC" in out
    assert main(["report", str(a / "run_*.jsonl")]) == 0
    rc = main(["gate", "--baseline", str(a / "summary.json"), "--candidate", str(b / "summary.json")])
    assert rc in (0, 1)
