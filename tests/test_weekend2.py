"""Weekend 2 features: speakable text, first-phrase cap, first-phrase mark,
conversation-mode bench, charts."""

import asyncio
import json

import pytest

from rtlab import tracing as tr
from rtlab.chunking import phrases
from rtlab.engine import STAIRCASE, Engine
from rtlab.speakable import speakable
from rtlab.stages.base import AudioClip
from rtlab.stages.fake import FakeLLM, FakeSTT, FakeTTS, RecordingSink


@pytest.mark.parametrize("raw,spoken", [
    ("Sure! Here's a **fun fact**: octopuses have *three* hearts! 🐙", "Sure! Here's a fun fact: octopuses have three hearts!"),
    ("## Tips\n- Breathe slowly.\n- Take a walk. 😊", "Tips Breathe slowly. Take a walk."),
    ("1. Pack a tent\n2) Bring water", "Pack a tent Bring water"),
    ("See [the guide](http://x.y) for `details`.", "See the guide for details."),
    ("¡Gracias! 😊", "¡Gracias!"),
    ("It costs 3.5 dollars, about 20% more.", "It costs 3.5 dollars, about 20% more."),
])
def test_speakable_strips_markup_not_words(raw, spoken):
    assert speakable(raw) == spoken


async def agen(items):
    for i in items:
        yield i


def collect(toks, **kw):
    async def go():
        return [p async for p in phrases(agen(toks), **kw)]
    return asyncio.run(go())


def test_first_phrase_word_cap_only_applies_without_early_boundary():
    long_clause = ["A", " great", " way", " to", " start", " your", " morning", " is", " with", " water."]
    out = collect(long_clause, policy="clause", max_first_words=6)
    assert out == ["A great way to start your", "morning is with water."]
    early = ["Sure", " thing,", " a", " great", " way", " to", " start", " is", " water."]
    assert collect(early, policy="clause", max_first_words=6, min_chars=4) == ["Sure thing,", "a great way to start is water."]


def test_word_cap_waits_for_next_word_to_start():
    # "start" might still be streaming ("start" -> "starting"), so don't cut until the next word begins
    out = collect(["one two three four five six", " seven."], policy="clause", max_first_words=6)
    assert out == ["one two three four five six", "seven."]


def test_v2a_marks_first_phrase_and_sends_clean_text_to_tts():
    async def go():
        llm = FakeLLM(reply="**Great** question! 😊 Here is the answer.", first_token_delay_s=0, per_token_delay_s=0)
        tts = FakeTTS(first_chunk_delay_s=0, per_chunk_delay_s=0)
        eng = Engine(FakeSTT(delay_s=0), llm, tts, RecordingSink(), tr.Tracer(run_id="t"), STAIRCASE["v2a"])
        trace = await eng.on_turn_end(AudioClip(pcm=b"", reference_text="hi"))
        await eng.wait_turn()
        return trace, tts

    trace, tts = asyncio.run(go())
    assert tts.phrases == ["Great question!", "Here is the answer."]
    m = trace.marks_ns
    assert m[tr.LLM_FIRST_TOKEN] <= m[tr.LLM_FIRST_PHRASE] <= m[tr.TTS_FIRST_AUDIO]
    assert "first_phrase" in trace.stage_durations_ms()


def test_old_traces_without_first_phrase_still_summarize():
    t = tr.TurnTrace("r", "t")
    for name, ms in [(tr.VAD_END, 0), (tr.STT_FINAL, 100), (tr.LLM_FIRST_TOKEN, 200), (tr.TTS_FIRST_AUDIO, 900), (tr.FIRST_OUTPUT, 900)]:
        t.mark(name, ms * 1_000_000)
    assert t.stage_durations_ms() == {"stt": 100, "llm_ttft": 100, "tts_ttfa": 700, "output": 0}


def test_bench_conversation_mode_keeps_history(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("httpx")
    from test_real_pipeline import ScriptedScorer, sse_server, write_clip

    from rtlab import bench, cli, testset
    from rtlab.audio import vad as vadmod
    from rtlab.stages.real import LlamaServerLLM

    (tmp_path / "p.txt").write_text("c01 | first\nc02 | second\nc03 | third\n")
    for c in ("c01", "c02", "c03"):
        write_clip(tmp_path / "clips" / f"{c}.wav")
    testset.build_manifest(tmp_path, "v1", dict(testset.read_prompts(tmp_path / "p.txt")))
    monkeypatch.setattr(vadmod, "SileroScorer", lambda: ScriptedScorer([0.9] * 10 + [0.0] * 80))
    sent = []
    monkeypatch.setattr(bench, "build_stages", lambda a: (FakeSTT(delay_s=0), LlamaServerLLM(base_url="http://test", cache_prompt=a.cache_prompt, client=sse_server(["Okay."], sent)), FakeTTS(first_chunk_delay_s=0, per_chunk_delay_s=0)))
    out = tmp_path / "out"
    assert cli.main(["bench", "--config", "v2b", "--testset", str(tmp_path / "manifest.json"), "--runs", "3", "--warmup", "0",
                     "--pace", "0", "--conversation", "--cache-prompt", "--out", str(out)]) == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["conversation_mode"] is True and s["stages_config"]["llm"]["cache_prompt"] is True
    assert s["engine_config"]["label"] == "v2b" and s["engine_config"]["max_first_words"] == 6
    # within a run, each request carries the growing history: 1 system + 2n-1 messages
    assert [len(b["messages"]) for b in sent[:3]] == [2, 4, 6]
    assert all(b["cache_prompt"] is True for b in sent)


def test_charts_render_from_real_style_summaries(tmp_path):
    pytest.importorskip("matplotlib")
    from rtlab.charts import make_charts

    folders = []
    for i, cfg in enumerate(["v0", "v2"]):
        d = tmp_path / cfg
        d.mkdir()
        s = {"meta": {"config": cfg, "synthetic": False}, "ttfo_ms": {"p50": 2000 - i * 500, "p95": 4000 - i * 1000},
             "per_run": {"a": {"ttfo_p95_ms": 3900}, "b": {"ttfo_p95_ms": 4100}},
             "stages_ms": {"stt": {"p50": 500}, "llm_ttft": {"p50": 100}, "tts_ttfa": {"p50": 1200}}}
        (d / "summary.json").write_text(json.dumps(s))
        folders.append(str(d))
    paths = make_charts(folders, str(tmp_path / "img"))
    assert all(p.exists() and p.stat().st_size > 1000 for p in paths)
    (tmp_path / "v0" / "summary.json").write_text(json.dumps({"meta": {"synthetic": True}}))
    with pytest.raises(ValueError, match="SYNTHETIC"):
        make_charts(folders, str(tmp_path / "img"))
