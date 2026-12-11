"""Tests for the real-pipeline plumbing that don't need model weights:
the llama-server client (against a mock server), end-of-turn logic, the
test-set manifest, and `rtlab bench` end to end with stand-in stages."""

import asyncio
import json

import numpy as np
import pytest

httpx = pytest.importorskip("httpx")
sf = pytest.importorskip("soundfile")
pytest.importorskip("jiwer")

from rtlab import testset  # noqa: E402
from rtlab.audio import vad as vadmod  # noqa: E402
from rtlab.stages.real import LlamaServerLLM  # noqa: E402


def sse_server(pieces, record=None):
    def handler(request: httpx.Request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "test-model.gguf"}]})
        if record is not None:
            record.append(json.loads(request.content))
        lines = [f"data: {json.dumps({'choices': [{'delta': {'content': p}}]})}" for p in pieces]
        lines.append("data: " + json.dumps({"choices": [{"delta": {}}], "timings": {"prompt_ms": 12.5}}))
        lines.append("data: [DONE]")
        return httpx.Response(200, text="\n\n".join(lines) + "\n\n", headers={"content-type": "text/event-stream"})
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://test")


def test_llama_server_stream_parses_sse_and_sends_params():
    sent = []
    llm = LlamaServerLLM(base_url="http://test", client=sse_server(["Hel", "lo", " there."], sent))

    async def go():
        return [p async for p in llm.stream([{"role": "user", "content": "hi"}])], await llm.model_info()

    pieces, info = asyncio.run(go())
    assert "".join(pieces) == "Hello there."
    assert llm.last_timings == {"prompt_ms": 12.5}
    assert sent[0]["stream"] is True and sent[0]["cache_prompt"] is False and sent[0]["temperature"] == 0.0
    assert info["data"][0]["id"] == "test-model.gguf"


class ScriptedScorer:
    """Returns a scripted probability per frame (instead of the real model)."""
    def __init__(self, probs):
        self.probs, self.i = probs, 0
    def reset(self):
        self.i = 0
    def score(self, frame):
        p = self.probs[self.i] if self.i < len(self.probs) else 0.0
        self.i += 1
        return p


def test_end_of_turn_needs_hangover_and_ignores_short_pauses():
    # 10 speech frames, 5-frame pause (160 ms), 10 speech, then silence
    probs = [0.9] * 10 + [0.1] * 5 + [0.9] * 10 + [0.0] * 40
    det = vadmod.EndOfTurnDetector(ScriptedScorer(probs), hangover_ms=400)
    start, end = vadmod.find_turn(det, np.zeros(len(probs) * vadmod.FRAME, dtype=np.float32))
    assert start == 0
    # turn ends 400 ms (~13 frames) after the last speech frame (frame 25)
    assert end == (25 + det.hangover_frames) * vadmod.FRAME


def write_clip(path, seconds=1.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.zeros(int(16000 * seconds), dtype=np.float32), 16000, subtype="PCM_16")


def test_manifest_build_and_checksum_verification(tmp_path):
    (tmp_path / "prompts.txt").write_text("# comment\nc01 | Hello there.\nc02 | Second one.\n")
    write_clip(tmp_path / "clips" / "c01.wav")
    write_clip(tmp_path / "clips" / "c02.wav", 0.5)
    m = testset.build_manifest(tmp_path, "v1", dict(testset.read_prompts(tmp_path / "prompts.txt")))
    ts = testset.load(m)
    assert [c.id for c in ts.clips] == ["c01", "c02"] and ts.clips[1].duration_s == 0.5
    write_clip(tmp_path / "clips" / "c02.wav", 0.6)  # change a clip without bumping the manifest
    with pytest.raises(ValueError, match="checksum mismatch"):
        testset.load(m)


def test_wer_normalizes_case_and_punctuation():
    assert testset.wer(["Hello, there!"], ["hello there"]) == 0.0
    assert testset.wer(["one two three four"], ["one two four"]) == 0.25


def test_bench_end_to_end_with_stand_in_stages(tmp_path, monkeypatch):
    from rtlab import bench, cli
    from rtlab.stages.fake import FakeSTT, FakeTTS

    (tmp_path / "p.txt").write_text("c01 | what time is it\nc02 | tell me a joke\n")
    for c in ("c01", "c02"):
        write_clip(tmp_path / "clips" / f"{c}.wav")
    testset.build_manifest(tmp_path, "v1", dict(testset.read_prompts(tmp_path / "p.txt")))

    probs = ([0.9] * 10 + [0.0] * 80)
    monkeypatch.setattr(vadmod, "SileroScorer", lambda: ScriptedScorer(probs))

    def fake_build(args):
        llm = LlamaServerLLM(base_url="http://test", client=sse_server(["Sure,", " it is noon.", " Anything else?"]))
        tts = FakeTTS(first_chunk_delay_s=0.001, per_chunk_delay_s=0.0)
        tts.rtf = 0.5
        return FakeSTT(delay_s=0.001), llm, tts
    monkeypatch.setattr(bench, "build_stages", fake_build)

    out = tmp_path / "out"
    rc = cli.main(["bench", "--config", "v2", "--testset", str(tmp_path / "manifest.json"), "--runs", "3",
                   "--warmup", "1", "--pace", "0", "--out", str(out)])
    assert rc == 0
    s = json.loads((out / "summary.json").read_text())
    assert s["runs"] == 3 and s["turns"] == 6
    assert s["stt_wer"] == 0.0  # FakeSTT returns the reference text
    assert s["testset"]["version"] == "v1" and s["meta"]["synthetic"] is False
    assert s["stages_config"]["llm"]["server_model_id"] == "test-model.gguf"
    line = json.loads((out / "run_00.jsonl").read_text().splitlines()[0])
    assert line["meta"]["reply"] == "Sure, it is noon. Anything else?"
    assert line["meta"]["llm_server_timings"] == {"prompt_ms": 12.5}
