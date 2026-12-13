"""Weekend 3 features: v2c profile, block history trimming (prompt cache),
second-phrase cap and pause measurement, buffered sink, scripted barge-in,
answers + LLM judge."""

import argparse
import asyncio
import json
import os

import pytest

from rtlab import profiles, stats
from rtlab import tracing as tr
from rtlab.chunking import phrases
from rtlab.engine import STAIRCASE, Engine, EngineConfig
from rtlab.stages.base import AudioClip
from rtlab.stages.fake import BufferedSink, FakeLLM, FakeSTT, FakeTTS, RecordingSink


async def agen(items):
    for i in items:
        yield i


def collect(toks, **kw):
    async def go():
        return [p async for p in phrases(agen(toks), **kw)]
    return asyncio.run(go())


# ------------------------------------------------------------------ chunking
def test_second_phrase_cap_and_clause_boundary():
    words = "A great way to start your morning is with a glass of water and a short walk outside in the sun. Then eat."
    toks = [w if i == 0 else " " + w for i, w in enumerate(words.split(" "))]
    out = collect(toks, policy="clause", max_first_words=6, max_second_words=8)
    assert out[0] == "A great way to start your"
    assert out[1] == "morning is with a glass of water and"
    assert out[2] == "a short walk outside in the sun."
    # a comma inside the second phrase ends it early
    toks2 = ["Sure", " thing,", " eggs", " take", " six", " minutes,", " then", " cool", " them", " in", " cold", " water", " for", " a", " minute."]
    out2 = collect(toks2, policy="clause", max_first_words=6, max_second_words=12, min_chars=4)
    assert out2 == ["Sure thing,", "eggs take six minutes,", "then cool them in cold water for a minute."]


def test_v2b_behaviour_unchanged_without_second_cap():
    long_clause = ["A", " great", " way", " to", " start", " your", " morning", " is", " with", " water."]
    assert collect(long_clause, policy="clause", max_first_words=6) == ["A great way to start your", "morning is with water."]


# ------------------------------------------------------- history and caching
def _conversation_requests(trim: str, turns: int = 20) -> list[list[dict]]:
    class SpyLLM(FakeLLM):
        def __init__(self):
            super().__init__(reply="Okay.", first_token_delay_s=0, per_token_delay_s=0)
            self.sent = []

        async def stream(self, messages):
            self.sent.append([dict(m) for m in messages])
            async for t in super().stream(messages):
                yield t

    async def go():
        llm = SpyLLM()
        eng = Engine(FakeSTT(delay_s=0), llm, FakeTTS(first_chunk_delay_s=0, per_chunk_delay_s=0), RecordingSink(),
                     tr.Tracer(run_id="t"), EngineConfig(history_trim=trim, max_history_turns=8))
        for i in range(turns):
            await eng.on_turn_end(AudioClip(pcm=b"", reference_text=f"question {i}"))
            await eng.wait_turn()
        return llm.sent

    return asyncio.run(go())


def _prefix_hits(sent):
    """A request can reuse the cache if the previous request is a prefix of it."""
    return [prev == cur[: len(prev)] for prev, cur in zip(sent, sent[1:])]


def test_sliding_history_breaks_the_prompt_prefix_every_turn_after_8():
    hits = _prefix_hits(_conversation_requests("sliding"))
    assert all(hits[:7]) and not any(hits[7:])  # weekend 2's conv-cache pattern: misses from turn 8 on


def test_block_history_keeps_the_prefix_most_turns():
    sent = _conversation_requests("block")
    hits = _prefix_hits(sent)
    assert sum(hits) >= 15  # only a few misses, when a block is dropped
    for msgs in sent:
        assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
        assert len(msgs) <= 1 + 16 + 1


def test_cache_stats_and_report():
    traces = []
    for i, (cache_n, prompt_n) in enumerate([(19, 17), (102, 22), (0, 1017), (991, 1)]):
        t = tr.TurnTrace("r00", f"t{i}")
        t.mark(tr.VAD_END, 0)
        t.mark(tr.STT_FINAL, 100_000_000)
        t.mark(tr.LLM_FIRST_TOKEN, 150_000_000)
        t.mark(tr.FIRST_OUTPUT, 500_000_000)
        t.meta.update(conversation_turn=i, prompt_messages=2 * i + 2, llm_server_timings={"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": 50})
        traces.append(t)
    s = stats.summarize(traces)
    assert s["llm_cache"]["turns"] == 4 and s["llm_cache"]["miss_turns"] == 1
    from rtlab.report import cache_text
    text = cache_text(traces)
    assert text.count("MISS") == 1 + 1  # one row, plus the explanation line


# ------------------------------------------------- pauses and buffered sink
def _gap_run(sink):
    async def go():
        llm = FakeLLM(reply="One two three four five six. Seven eight nine ten.", first_token_delay_s=0, per_token_delay_s=0)
        tts = FakeTTS(first_chunk_delay_s=0.08, per_chunk_delay_s=0, chunks_per_phrase=2)
        eng = Engine(FakeSTT(delay_s=0), llm, tts, sink, tr.Tracer(run_id="g"), STAIRCASE["v2b"])
        trace = await eng.on_turn_end(AudioClip(pcm=b"", reference_text="hi"))
        await eng.wait_turn()
        return trace
    return asyncio.run(go())


def test_paced_sink_makes_tts_wait_and_creates_a_pause_buffered_does_not():
    paced = _gap_run(RecordingSink(pace=1.0))
    buffered = _gap_run(BufferedSink())
    assert paced.meta["playback_gaps_ms"][0] >= 50  # TTS of phrase 2 only started after phrase 1 "played"
    assert buffered.meta["playback_gaps_ms"][0] == 0  # synthesized while phrase 1 played, like live mode
    s = stats.summarize([paced])
    assert s["playback_gaps"]["turns_with_2plus_phrases"] == 1


def test_buffered_sink_clock_stop_and_drain():
    now = [0.0]
    slept = []

    async def fake_sleep(s):
        slept.append(s)
        now[0] += s

    sink = BufferedSink(clock=lambda: now[0], sleep=fake_sleep)
    from rtlab.stages.base import AudioChunk
    chunk = AudioChunk(pcm=b"\x00" * 4800, sample_rate=24000)  # 0.1 s

    async def go():
        for _ in range(5):
            await sink.play(chunk)
        assert sink.playing
        now[0] += 0.2
        await sink.stop()
        assert not sink.playing and abs(sink.cut_s - 0.3) < 1e-9
        await sink.play(chunk)
        await sink.drain()
        assert not sink.playing
    asyncio.run(go())
    assert abs(slept[-1] - 0.1) < 1e-9


def test_speech_during_buffered_playback_counts_as_interruption():
    async def go():
        sink = BufferedSink()
        llm = FakeLLM(reply="Here is a long answer, with several parts. And more of it here.", first_token_delay_s=0, per_token_delay_s=0)
        eng = Engine(FakeSTT(delay_s=0), llm, FakeTTS(first_chunk_delay_s=0, per_chunk_delay_s=0), sink, tr.Tracer(run_id="b"), STAIRCASE["v2c"])
        trace = await eng.on_turn_end(AudioClip(pcm=b"", reference_text="hi"))
        await eng.wait_turn()
        assert eng.state.name == "LISTENING" and sink.playing  # generation done, audio still "playing"
        await eng.on_speech_start()
        return trace, sink, eng
    trace, sink, eng = asyncio.run(go())
    assert trace.meta["cut_during_playback"] and trace.interrupt_reaction_ms is not None
    assert not sink.playing and eng.state.name == "USER_SPEAKING"


# ------------------------------------------------------------------ profiles
def _ns(**kw):
    base = dict(config="v2c", stt_model=None, stt_threads=None, tts_threads=None, cache_prompt=None, omp_wait_policy=None, sink=None, history_trim=None)
    return argparse.Namespace(**{**base, **kw})


def test_v2c_profile_fills_weekend2_winners_and_flags_win():
    a = _ns()
    filled = profiles.apply(a)
    assert (a.stt_model, a.stt_threads, a.tts_threads, a.cache_prompt, a.omp_wait_policy, a.sink) == ("tiny.en", 4, 4, True, "PASSIVE", "buffered")
    assert "stt_model" in filled
    b = _ns(stt_model="base.en", cache_prompt=False)
    profiles.apply(b)
    assert b.stt_model == "base.en" and b.cache_prompt is False and b.stt_threads == 4
    old = _ns(config="v2b")
    profiles.apply(old)
    assert (old.stt_model, old.stt_threads, old.cache_prompt, old.sink, old.omp_wait_policy) == ("base.en", 0, False, "paced", None)


def test_omp_env_set_only_when_not_already_set(monkeypatch):
    monkeypatch.delenv("OMP_WAIT_POLICY", raising=False)
    profiles.set_env(_ns(omp_wait_policy="PASSIVE"))
    assert os.environ["OMP_WAIT_POLICY"] == "PASSIVE"
    monkeypatch.setenv("OMP_WAIT_POLICY", "ACTIVE")
    profiles.set_env(_ns(omp_wait_policy="PASSIVE"))
    assert os.environ["OMP_WAIT_POLICY"] == "ACTIVE"


def test_v3_uses_spoken_short_prompt_and_both_caps():
    v3 = STAIRCASE["v3"]
    assert "read aloud" in v3.system_prompt and v3.max_first_words == 6 and v3.max_second_words == 12
    assert v3.history_trim == "block" and STAIRCASE["v2c"].system_prompt == STAIRCASE["v2b"].system_prompt


# ----------------------------------------------------------- bench + bargein
def _make_testset(tmp_path, folder, lines):
    from test_real_pipeline import write_clip

    from rtlab import testset
    d = tmp_path / folder
    d.mkdir()
    (d / "p.txt").write_text("\n".join(f"{i} | {t}" for i, t in lines) + "\n")
    for i, _ in lines:
        write_clip(d / "clips" / f"{i}.wav", 1.5)
    return testset.build_manifest(d, "v1", dict(testset.read_prompts(d / "p.txt")))


def test_bench_v2c_records_profile_sink_and_gaps(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("soundfile")
    pytest.importorskip("jiwer")
    from test_real_pipeline import ScriptedScorer

    from rtlab import bench, cli
    from rtlab.audio import vad as vadmod

    monkeypatch.setenv("OMP_WAIT_POLICY", "ACTIVE")  # keep the test from changing the process env
    m = _make_testset(tmp_path, "ts", [("c01", "first question"), ("c02", "second question")])
    monkeypatch.setattr(vadmod, "SileroScorer", lambda: ScriptedScorer([0.9] * 10 + [0.0] * 80))
    seen = {}

    def fake_build(a):
        seen.update(stt_model=a.stt_model, threads=(a.stt_threads, a.tts_threads), cache=a.cache_prompt)
        return (FakeSTT(delay_s=0), FakeLLM(reply="One two three four five six seven. Eight nine.", first_token_delay_s=0, per_token_delay_s=0),
                FakeTTS(first_chunk_delay_s=0, per_chunk_delay_s=0))
    monkeypatch.setattr(bench, "build_stages", fake_build)
    out = tmp_path / "out"
    assert cli.main(["bench", "--config", "v2c", "--testset", str(m), "--runs", "3", "--warmup", "0", "--pace", "0", "--out", str(out)]) == 0
    s = json.loads((out / "summary.json").read_text())
    assert seen == {"stt_model": "tiny.en", "threads": (4, 4), "cache": True}
    assert s["stages_config"]["sink"] == "buffered" and s["engine_config"]["history_trim"] == "block"
    assert s["meta"]["from_profile"]["stt_model"] == "tiny.en"
    assert "playback_gaps" in s


def test_bargein_end_to_end_with_stand_in_stages(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    pytest.importorskip("soundfile")
    pytest.importorskip("jiwer")
    from test_real_pipeline import ScriptedScorer

    from rtlab import bench, cli
    from rtlab.audio import vad as vadmod

    monkeypatch.setenv("OMP_WAIT_POLICY", "ACTIVE")
    main = _make_testset(tmp_path, "ts", [("c01", "tell me a story"), ("c02", "tell me another")])
    inter = _make_testset(tmp_path, "bi", [("b01", "wait stop")])
    monkeypatch.setattr(vadmod, "SileroScorer", lambda: ScriptedScorer([0.9] * 10 + [0.0] * 80))
    reply = " ".join(f"word{i}," if i % 5 == 4 else f"word{i}" for i in range(40))
    monkeypatch.setattr(bench, "build_stages", lambda a: (
        FakeSTT(delay_s=0),
        FakeLLM(reply=reply, first_token_delay_s=0, per_token_delay_s=0.02),
        FakeTTS(first_chunk_delay_s=0.001, per_chunk_delay_s=0)))
    out = tmp_path / "out"
    assert cli.main(["bargein", "--config", "v3", "--testset", str(main), "--interrupters", str(inter), "--runs", "1",
                     "--warmup", "0", "--after-ms", "10", "20", "--out", str(out)]) == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["bargein_counts"]["trials"] == 2 and s["bargein_counts"]["interrupted"] == 2
    b = s["barge_in_ms"]
    # VAD needs 3 frames (96 ms) of speech before it fires; then the engine silences output
    assert 80 <= b["onset_to_detect"]["p50"] <= 400
    assert b["onset_to_silence"]["p50"] >= b["onset_to_detect"]["p50"]
    assert s["ttfo_after_barge_in_ms"]["n"] == 2
    rows = [json.loads(line) for line in (out / "run_00.jsonl").read_text().splitlines()]
    assert sum(1 for r in rows if r["meta"].get("bargein") == "interrupted") == 2


# ---------------------------------------------------------- answers + judge
def test_parsers_and_order_combination():
    from rtlab.quality import combine_orders, parse_rating, parse_verdict, sign_test_p

    assert parse_rating("Good.\nRating: [[8]]") == 8.0 and parse_rating("Rating: 8") is None and parse_rating("[[12]]") == 10.0
    assert parse_verdict("Verdict: [[2]]") == "2" and parse_verdict("[[tie]]") == "TIE" and parse_verdict("B") is None
    assert combine_orders("1", "2") == ("A", True)       # A first: A wins; B first: response 2 (A) wins
    assert combine_orders("1", "1") == ("tie", False)    # judge always picks the first one: position bias
    assert combine_orders("2", "TIE") == ("B", False)
    assert sign_test_p(10, 10) == 1.0 and sign_test_p(0, 10) < 0.01


def test_judge_prompt_set_is_valid():
    from rtlab.quality import read_prompt_set

    rows = read_prompt_set("testset/judge_prompts_v1.txt")
    assert len(rows) == 40 and sum(1 for r in rows if r["reference"]) >= 25
    assert rows[20]["id"] == "j21" and rows[20]["reference"] == "391."


def _judge_client(replies):
    httpx = pytest.importorskip("httpx")
    from rtlab.quality import JudgeClient

    sent = []

    def handler(request):
        body = json.loads(request.content)
        sent.append(body)
        return httpx.Response(200, json={"choices": [{"message": {"content": replies(body)}}]})

    return JudgeClient("https://judge.test/v1", "judge-model", "k", http=httpx.Client(transport=httpx.MockTransport(handler))), sent


def _answers(path, replies):
    path.write_text("".join(json.dumps({"id": f"j{i:02d}", "prompt": f"q{i}", "reference": "ref" if i == 0 else None, "reply": r,
                                        "words": len(r.split())}) + "\n" for i, r in enumerate(replies)))
    return path


def test_judge_single_scores_saves_and_resumes(tmp_path):
    from rtlab.quality import judge_single

    a = _answers(tmp_path / "a.jsonl", ["Canberra.", "I don't know.", "Fine answer."])
    client, sent = _judge_client(lambda b: "ok\nRating: [[3]]" if "I don't know" in b["messages"][0]["content"] else "ok\nRating: [[9]]")
    out, s = judge_single(client, a)
    assert s["scored"] == 3 and s["lowest"][0]["score"] == 3 and abs(s["mean"] - 7.0) < 1e-9
    assert "[REFERENCE]" in sent[0]["messages"][0]["content"] and "[REFERENCE]" not in sent[1]["messages"][0]["content"]
    assert sent[0]["temperature"] == 0.0 and sent[0]["model"] == "judge-model"
    judge_single(client, a)  # second run reuses saved scores: no new calls
    assert len(sent) == 3


def test_judge_pairwise_swaps_order(tmp_path):
    from rtlab.quality import judge_pairwise

    a = _answers(tmp_path / "long.jsonl", ["A long answer one.", "A long answer two.", "Same."])
    b = _answers(tmp_path / "short.jsonl", ["Short one.", "Short two.", "Same."])

    def replies(body):
        p = body["messages"][0]["content"]
        r1 = p.split("[RESPONSE 1]")[1].split("[RESPONSE 2]")[0]
        if "Same." in r1:
            return "Verdict: [[TIE]]"
        return "Verdict: [[1]]" if "Short" in r1 else "Verdict: [[2]]"  # judge consistently prefers the short reply
    client, sent = _judge_client(replies)
    out, s = judge_pairwise(client, a, b)
    assert len(sent) == 6
    assert (s["a_wins"], s["b_wins"], s["ties"]) == (0, 2, 1) and s["order_consistent_pct"] == 100
    assert "no clear difference" in s["verdict"]  # 2 prompts can't prove anything


def test_collect_answers_records_speed_and_spoken_text(tmp_path):
    httpx = pytest.importorskip("httpx")
    from rtlab.quality import collect_answers
    from rtlab.stages.real import LlamaServerLLM

    sent = []

    def handler(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "qwen-q8_0.gguf"}]})
        sent.append(json.loads(request.content))
        lines = [f"data: {json.dumps({'choices': [{'delta': {'content': p}}]})}" for p in ["**Canberra** ", "is the capital. 🇦🇺"]]
        lines.append("data: " + json.dumps({"choices": [{"delta": {}}], "timings": {"prompt_n": 40, "prompt_per_second": 400.0, "predicted_n": 9, "predicted_per_second": 60.0}}))
        lines.append("data: [DONE]")
        return httpx.Response(200, text="\n\n".join(lines) + "\n\n")

    llm = LlamaServerLLM(base_url="http://test", client=httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test"))
    prompts = tmp_path / "p.txt"
    prompts.write_text("j01 | What's the capital of Australia? | Canberra.\nj02 | Another?\n")
    args = argparse.Namespace(config="v3", prompts=str(prompts), llm_url="http://test", llm_label="Q8_0", max_tokens=150, warmup=1, out=str(tmp_path / "a.jsonl"))
    path, s = asyncio.run(collect_answers(args, llm=llm))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["reply"] == "Canberra is the capital." and rows[0]["reference"] == "Canberra."
    assert rows[0]["gen_tok_per_s"] == 60.0 and s["server_model_id"] == "qwen-q8_0.gguf" and s["n"] == 2
    assert len(sent) == 3 and all(b["cache_prompt"] is False for b in sent)  # 1 warm-up + 2 prompts
    assert "read aloud" in sent[0]["messages"][0]["content"]
