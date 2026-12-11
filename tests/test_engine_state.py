"""State machine tests: turn-taking, barge-in, cancellation.

Uses fake stages, so no models or audio devices are needed. Tests assert on
ordering and state, not on wall-clock numbers. They never rely on a sleep
being "long enough": they wait for a condition (with a generous timeout), and
FakeLLM.hold_after keeps generation in flight deterministically. That matters
on Windows, where asyncio sleeps round up to ~15 ms timer ticks.
"""

import asyncio

import pytest

from rtlab import tracing as tr
from rtlab.engine import STAIRCASE, Engine, EngineConfig, InvalidTransition, State
from rtlab.engine.states import check_transition
from rtlab.stages.base import AudioClip
from rtlab.stages.fake import FakeLLM, FakeSTT, FakeTTS, RecordingSink


def make(config: EngineConfig | None = None, **llm_kw):
    stt = FakeSTT(delay_s=0.005)
    llm = FakeLLM(first_token_delay_s=0.005, per_token_delay_s=0.002, **llm_kw)
    tts = FakeTTS(first_chunk_delay_s=0.003, per_chunk_delay_s=0.002)
    sink = RecordingSink()
    tracer = tr.Tracer(run_id="test")
    eng = Engine(stt, llm, tts, sink, tracer, config or STAIRCASE["v1"])
    return eng, stt, llm, tts, sink, tracer


def clip(text="hello there"):
    return AudioClip(pcm=b"", clip_id="c", reference_text=text)


def run(coro):
    return asyncio.run(coro)


async def wait_until(pred, timeout=10.0):
    async def _w():
        while not pred():
            await asyncio.sleep(0.001)
    await asyncio.wait_for(_w(), timeout)


async def wait_for_state(eng, state, timeout=10.0):
    await wait_until(lambda: eng.state == state, timeout)


# ---------------------------------------------------------------- turn taking
def test_normal_turn_goes_through_all_states_and_marks_waterfall():
    async def go():
        eng, stt, llm, tts, sink, tracer = make()
        await eng.on_speech_start()
        trace = await eng.on_turn_end(clip())
        assert eng.state == State.THINKING
        await eng.wait_turn()
        return eng, trace, sink

    eng, trace, sink = run(go())
    assert eng.state == State.LISTENING
    assert [b for _, b in eng.transitions] == [State.USER_SPEAKING, State.THINKING, State.SPEAKING, State.LISTENING]
    m = trace.marks_ns
    assert m[tr.VAD_END] <= m[tr.STT_FINAL] <= m[tr.LLM_FIRST_TOKEN] <= m[tr.TTS_FIRST_AUDIO] <= m[tr.FIRST_OUTPUT]
    assert tr.TURN_DONE in m and not trace.cancelled
    assert trace.ttfo_ms is not None and trace.ttfo_ms >= 0
    assert sink.played


def test_history_records_user_and_assistant():
    async def go():
        eng, *_ = make()
        await eng.on_turn_end(clip("what time is it"))
        await eng.wait_turn()
        return eng

    eng = run(go())
    assert eng.history[0] == {"role": "user", "content": "what time is it"}
    assert eng.history[1]["role"] == "assistant" and eng.history[1]["content"]


def test_two_turns_in_a_row_get_separate_traces():
    async def go():
        eng, *_, tracer = make()
        for t in ("one", "two"):
            await eng.on_speech_start()
            await eng.on_turn_end(clip(t))
            await eng.wait_turn()
        return tracer

    tracer = run(go())
    assert len(tracer.turns) == 2
    assert tracer.turns[0].turn_id != tracer.turns[1].turn_id
    assert all(tr.FIRST_OUTPUT in t.marks_ns for t in tracer.turns)


# ------------------------------------------------------------------ chunking
@pytest.mark.parametrize("label,expected_first", [
    ("v0", "Sure, I can help with that. Here is a short answer for you."),
    ("v1", "Sure, I can help with that."),
    ("v2", "Sure, I can help with that."),  # first comma is before min_phrase_chars
])
def test_staircase_first_phrase(label, expected_first):
    async def go():
        eng, _, _, tts, *_ = make(STAIRCASE[label])
        await eng.on_turn_end(clip())
        await eng.wait_turn()
        return tts

    tts = run(go())
    assert tts.phrases[0] == expected_first


def test_v2_speaks_first_clause_early():
    reply = "Well, octopuses have three hearts and blue blood. Neat, right?"
    async def go():
        eng, _, _, tts, *_ = make(STAIRCASE["v2"], reply=reply)
        eng.config.min_phrase_chars = 4
        await eng.on_turn_end(clip())
        await eng.wait_turn()
        return tts

    tts = run(go())
    assert tts.phrases[0] == "Well,"
    # after the first clause, chunking falls back to sentences
    assert tts.phrases[1] == "octopuses have three hearts and blue blood."


# ------------------------------------------------------------------ barge-in
def test_barge_in_while_speaking_cancels_and_silences():
    async def go():
        eng, _, llm, tts, sink, tracer = make(reply="Hello there, friend. And more words follow.", hold_after=4)
        await eng.on_speech_start()
        trace = await eng.on_turn_end(clip())
        await wait_for_state(eng, State.SPEAKING)
        await eng.on_speech_start()  # barge-in
        return eng, llm, sink, trace

    eng, llm, sink, trace = run(go())
    assert eng.state == State.USER_SPEAKING
    assert (State.SPEAKING, State.INTERRUPTED) in eng.transitions
    assert trace.cancelled
    assert sink.stops == 1
    assert llm.cancelled == 1, "in-flight LLM generation must be cancelled"
    assert trace.interrupt_reaction_ms is not None and trace.interrupt_reaction_ms >= 0
    assert tr.TURN_DONE not in trace.marks_ns


def test_barge_in_while_thinking_cancels_before_any_audio():
    async def go():
        eng, _, llm, tts, sink, _ = make(hold_after=0)  # stuck before the first token
        await eng.on_speech_start()
        trace = await eng.on_turn_end(clip())
        await wait_until(lambda: llm.started == 1)
        assert eng.state == State.THINKING
        await eng.on_speech_start()
        return eng, llm, sink, trace

    eng, llm, sink, trace = run(go())
    assert (State.THINKING, State.INTERRUPTED) in eng.transitions
    assert sink.played == []
    assert tr.FIRST_OUTPUT not in trace.marks_ns
    assert llm.cancelled == 1


def test_after_barge_in_next_turn_works_and_history_has_only_heard_text():
    async def go():
        eng, _, llm, tts, sink, tracer = make(reply="First sentence here. more more more more.", hold_after=4)
        await eng.on_speech_start()
        await eng.on_turn_end(clip("tell me something"))
        # wait until the first phrase has been fully spoken (LLM is held after it)
        await wait_until(lambda: eng._turn is not None and len(eng._turn.spoken_phrases) == 1)
        await eng.on_speech_start()
        llm.reply, llm.hold_after = "Okay, stopping.", None
        trace2 = await eng.on_turn_end(clip("stop please"))
        await eng.wait_turn()
        return eng, tracer, trace2

    eng, tracer, trace2 = run(go())
    assert eng.state == State.LISTENING
    assert tracer.turns[0].cancelled and not trace2.cancelled
    interrupted = [h for h in eng.history if h["content"].endswith("[interrupted]")]
    assert len(interrupted) == 1
    assert "First sentence here." in interrupted[0]["content"]
    assert "more more more" not in interrupted[0]["content"].split("First sentence here.")[0]


def test_new_turn_end_without_speech_start_acts_as_barge_in():
    async def go():
        eng, _, llm, _, sink, tracer = make(reply="First part is here. Then more.", hold_after=5)
        await eng.on_turn_end(clip("a"))
        await wait_for_state(eng, State.SPEAKING)
        llm.reply, llm.hold_after = "Short answer.", None
        await eng.on_turn_end(clip("b"))
        await eng.wait_turn()
        return eng, tracer, sink, llm

    eng, tracer, sink, llm = run(go())
    assert tracer.turns[0].cancelled and not tracer.turns[1].cancelled
    assert sink.stops == 1
    assert llm.cancelled == 1
    assert eng.state == State.LISTENING


# --------------------------------------------------------------- failures
def test_stage_error_returns_to_listening_and_is_recorded():
    class BoomLLM:
        async def stream(self, messages):
            raise RuntimeError("model crashed")
            yield  # pragma: no cover

    async def go():
        eng, *_ = make()
        eng.llm = BoomLLM()
        trace = await eng.on_turn_end(clip())
        with pytest.raises(RuntimeError, match="model crashed"):
            await eng.wait_turn()
        return eng, trace

    eng, trace = run(go())
    assert eng.state == State.LISTENING
    assert "model crashed" in trace.meta["error"]


def test_shutdown_cancels_running_turn():
    async def go():
        eng, _, llm, *_ = make(hold_after=0)
        trace = await eng.on_turn_end(clip())
        await wait_until(lambda: llm.started == 1)
        await eng.shutdown()
        return eng, llm, trace

    eng, llm, trace = run(go())
    assert llm.cancelled == 1
    assert trace.cancelled and eng.state == State.LISTENING


def test_shutdown_during_stt_before_llm_starts():
    """Regression for the Windows report: shutting down while STT is still
    running must cancel cleanly even though the LLM never started."""
    async def go():
        eng, stt, llm, _, sink, _ = make()
        stt.delay_s = 30.0
        trace = await eng.on_turn_end(clip())
        await wait_until(lambda: stt.calls == 1)
        await eng.shutdown()
        return eng, llm, sink, trace

    eng, llm, sink, trace = run(go())
    assert llm.started == 0 and llm.cancelled == 0
    assert trace.cancelled and tr.STT_FINAL not in trace.marks_ns
    assert sink.played == [] and eng.state == State.LISTENING


def test_invalid_transition_raises():
    with pytest.raises(InvalidTransition):
        check_transition(State.LISTENING, State.SPEAKING)
    with pytest.raises(InvalidTransition):
        check_transition(State.INTERRUPTED, State.SPEAKING)
