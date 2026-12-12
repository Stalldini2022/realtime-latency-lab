"""Device selection and resampling, using a fake `sounddevice` modeled on a
real Windows laptop's device list (MME refuses non-native formats, WASAPI
only opens at the device's native rate and channel count)."""

import numpy as np
import pytest

from rtlab.audio.devices import AudioDeviceError, LinearResampler, candidates, open_stream

HOSTAPIS = ["MME", "Windows DirectSound", "Windows WASAPI", "Windows WDM-KS"]
# (name, hostapi, in, out, default rate)
DEVS = [
    ("Microsoft Sound Mapper - Input", 0, 2, 0, 44100),
    ("Microphone Array (AMD Audio Dev", 0, 4, 0, 44100),
    ("Microsoft Sound Mapper - Output", 0, 0, 2, 44100),
    ("Speakers (Soundwire Speakers (w", 0, 0, 6, 44100),
    ("Primary Sound Capture Driver", 1, 2, 0, 44100),
    ("Microphone Array (AMD Audio Device)", 1, 4, 0, 44100),
    ("Primary Sound Driver", 1, 0, 2, 44100),
    ("Speakers (Soundwire Speakers (with APO Extensions))", 1, 0, 6, 44100),
    ("Speakers (Soundwire Speakers (with APO Extensions))", 2, 0, 2, 48000),
    ("Microphone Array (AMD Audio Device)", 2, 4, 0, 48000),
    ("Microphone Array (AMDAfdInstall Wave Microphone - 1)", 3, 4, 0, 48000),
    ("Output 1 (AMD SoundWire Streaming UAJ Headset Earphone)", 3, 0, 2, 48000),
]
DEFAULTS = {0: (1, 3), 1: (5, 7), 2: (9, 8), 3: (-1, -1)}  # hostapi -> (default in, default out)


class FakeSD:
    def __init__(self, broken_hostapis=("MME",), native_channels_only=("Windows WASAPI",)):
        self.broken = broken_hostapis
        self.native_only = native_channels_only
        self.opened = []
        sd = self

        class _Stream:
            kind = None
            def __init__(self, device, samplerate, channels, dtype, blocksize, callback, extra_settings=None):
                name, h, i, o, rate = DEVS[device]
                host = HOSTAPIS[h]
                maxc = i if self.kind == "input" else o
                if host in sd.broken:
                    raise RuntimeError("Error opening stream: Unanticipated host error [PaErrorCode -9999] [MME error 1]")
                if samplerate != rate:
                    raise RuntimeError("Invalid sample rate")
                if host in sd.native_only and channels != maxc:
                    raise RuntimeError("Invalid number of channels")
                sd.opened.append((self.kind, device, samplerate, channels))
                self.callback = callback
            def start(self):
                pass
            def stop(self):
                pass
            def close(self):
                pass

        class InputStream(_Stream):
            kind = "input"

        class OutputStream(_Stream):
            kind = "output"

        self.InputStream, self.OutputStream = InputStream, OutputStream

    def query_hostapis(self):
        return [{"name": n, "default_input_device": DEFAULTS[i][0], "default_output_device": DEFAULTS[i][1]} for i, n in enumerate(HOSTAPIS)]

    def query_devices(self):
        return [{"name": n, "hostapi": h, "max_input_channels": i, "max_output_channels": o, "default_samplerate": r} for n, h, i, o, r in DEVS]


def test_windows_prefers_wasapi_defaults():
    sd = FakeSD()
    assert [c.index for c in candidates(sd, "output", platform="win32")] == [8, 7, 3]
    assert [c.index for c in candidates(sd, "input", platform="win32")] == [9, 5, 1]


def test_opens_wasapi_at_native_rate_and_channels_when_mme_fails():
    sd = FakeSD()
    _, out = open_stream(sd, "output", None, lambda c: None, platform="win32")
    _, mic = open_stream(sd, "input", None, lambda c: None, platform="win32")
    assert (out.index, out.samplerate, out.channels) == (8, 48000, 2)
    assert (mic.index, mic.samplerate, mic.channels) == (9, 48000, 4)


def test_device_by_name_or_index_including_wdm_ks_headset():
    sd = FakeSD()
    _, c = open_stream(sd, "output", "Headset Earphone", lambda c: None, platform="win32")
    assert c.index == 11 and c.hostapi == "Windows WDM-KS"
    _, c = open_stream(sd, "output", "8", lambda c: None, platform="win32")
    assert c.index == 8


def test_failure_lists_devices_and_flags():
    sd = FakeSD(broken_hostapis=tuple(HOSTAPIS))
    with pytest.raises(AudioDeviceError) as e:
        open_stream(sd, "output", None, lambda c: None, platform="win32")
    msg = str(e.value)
    assert "MME error 1" in msg and "--output-device" in msg and "Windows WASAPI" in msg
    with pytest.raises(AudioDeviceError, match="no output device name contains"):
        candidates(sd, "output", "nonexistent")


@pytest.mark.parametrize("src,dst", [(24000, 48000), (24000, 44100), (48000, 16000), (44100, 16000)])
def test_resampler_length_and_chunk_continuity(src, dst):
    t = np.arange(src) / src
    x = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)  # 1 s, 220 Hz
    whole = LinearResampler(src, dst)(x)
    rs = LinearResampler(src, dst)
    pieces = np.concatenate([rs(x[i:i + 777]) for i in range(0, len(x), 777)])
    assert abs(len(whole) - dst) <= 3 and abs(len(pieces) - len(whole)) <= 1
    n = min(len(whole), len(pieces))
    assert np.max(np.abs(whole[:n] - pieces[:n])) < 1e-4  # no clicks at chunk boundaries
    # the tone survives: compare with an ideal 220 Hz sine at the new rate (allow small delay from smoothing)
    ideal = 0.5 * np.sin(2 * np.pi * 220 * np.arange(n) / dst)
    best = min(np.mean(np.abs(pieces[k:n] - ideal[: n - k])) for k in range(0, 4))
    assert best < 0.02


def test_speaker_sink_upmixes_resamples_and_stops():
    import asyncio
    from rtlab.audio.io import SpeakerSink, f32_to_pcm16
    from rtlab.stages.base import AudioChunk

    sd = FakeSD(); sd.platform = "win32"
    sink = SpeakerSink(sample_rate=24000, sd=sd)
    assert (sink.device.index, sink.device.samplerate, sink.device.channels) == (8, 48000, 2)
    cb = sink._stream.callback
    asyncio.run(sink.play(AudioChunk(pcm=f32_to_pcm16(np.full(2400, 0.5, dtype=np.float32)), sample_rate=24000)))
    out = np.zeros((960, 2), dtype=np.float32)
    cb(out, 960, None, None)
    assert sink.playing and np.allclose(out[10:, 0], 0.5, atol=1e-3) and np.array_equal(out[:, 0], out[:, 1])
    asyncio.run(sink.stop())
    cb(out, 960, None, None)
    assert not sink.playing and np.all(out == 0)


def test_mic_stream_downmixes_four_channels_to_16k_frames():
    from rtlab.audio.io import MicStream

    sd = FakeSD(); sd.platform = "win32"
    frames = []
    mic = MicStream(frames.append, frame=512, sd=sd)
    assert (mic.device.index, mic.device.samplerate, mic.device.channels) == (9, 48000, 4)
    block = np.zeros((960, 4), dtype=np.float32)
    block[:, 0] = 0.4  # only one mic capsule hears it; the mix averages
    for _ in range(50):  # 1 s at 48 kHz
        mic._stream.callback(block, 960, None, None)
    assert len(frames) == 16000 // 512 and all(len(f) == 512 for f in frames)
    assert np.allclose(frames[5], 0.1, atol=1e-3)
