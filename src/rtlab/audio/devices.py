"""Robust microphone / speaker streams, mainly for Windows.

Windows audio devices often refuse to open at the rates our models use (16 kHz
in, 24 kHz out), especially through the old MME API (PortAudio error -9999,
"MME error 1"). So we:

1. pick the host API in preference order (WASAPI, then DirectSound, then MME
   on Windows; the system default elsewhere);
2. open the device at *its own* default sample rate and channel count;
3. resample in software between that rate and the model rate.

If nothing opens, ``AudioDeviceError`` carries a readable device list and the
flags to pick a device by hand (``--output-device`` / ``--input-device``).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np

HOSTAPI_PREFERENCE_WINDOWS = ["Windows WASAPI", "Windows DirectSound", "MME"]


class AudioDeviceError(RuntimeError):
    pass


class LinearResampler:
    """Streaming linear-interpolation resampler for mono float32 audio.

    Keeps the last input sample and the fractional read position between
    calls, so chunk boundaries don't click. When downsampling it applies a
    short moving average first to reduce aliasing (good enough for VAD and
    speech recognition; not audiophile quality)."""

    def __init__(self, src_rate: int, dst_rate: int):
        self.src, self.dst = int(src_rate), int(dst_rate)
        self.step = self.src / self.dst
        self.pos = 0.0
        self.tail = np.zeros(0, dtype=np.float32)
        self.smooth = int(np.ceil(self.step)) if self.step > 1.0 else 1
        self._ma_tail = np.zeros(self.smooth - 1, dtype=np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self.src == self.dst or len(x) == 0:
            return x
        if self.smooth > 1:
            padded = np.concatenate([self._ma_tail, x])
            self._ma_tail = padded[len(padded) - (self.smooth - 1):] if self.smooth > 1 else self._ma_tail
            x = np.convolve(padded, np.ones(self.smooth, dtype=np.float32) / self.smooth, mode="valid")
        buf = np.concatenate([self.tail, x])
        last = len(buf) - 1
        if last < 0 or self.pos > last:
            self.tail = buf[-1:]
            self.pos -= max(last, 0)
            return np.zeros(0, dtype=np.float32)
        n = int(np.floor((last - self.pos) / self.step)) + 1
        positions = self.pos + np.arange(n) * self.step
        out = np.interp(positions, np.arange(len(buf)), buf).astype(np.float32)
        self.pos = positions[-1] + self.step - last
        self.tail = buf[-1:]
        return out


@dataclass
class DeviceChoice:
    index: int
    name: str
    hostapi: str
    samplerate: int
    channels: int


def _hostapi_names(sd) -> list[str]:
    return [h["name"] for h in sd.query_hostapis()]


def candidates(sd, kind: str, wanted: str | int | None = None, platform: str = sys.platform) -> list[DeviceChoice]:
    """Ordered devices to try for ``kind`` ('input' or 'output')."""
    devices = list(sd.query_devices())
    hostapis = sd.query_hostapis()
    names = [h["name"] for h in hostapis]
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    default_key = "default_input_device" if kind == "input" else "default_output_device"

    def choice(i: int) -> DeviceChoice:
        d = devices[i]
        return DeviceChoice(i, d["name"], names[d["hostapi"]], int(d["default_samplerate"]), min(int(d[key]), 2))

    usable = [i for i, d in enumerate(devices) if d[key] > 0]

    if wanted is not None and str(wanted).strip() != "":
        if str(wanted).isdigit():
            i = int(wanted)
            if i not in usable:
                raise AudioDeviceError(f"device {i} has no {kind} channels.\n\n{device_table(sd)}")
            return [choice(i)]
        matches = [i for i in usable if str(wanted).lower() in devices[i]["name"].lower()]
        if not matches:
            raise AudioDeviceError(f"no {kind} device name contains {wanted!r}.\n\n{device_table(sd)}")
        order = _hostapi_order(names, platform)
        matches.sort(key=lambda i: order.index(devices[i]["hostapi"]) if devices[i]["hostapi"] in order else 99)
        return [choice(i) for i in matches]

    out: list[DeviceChoice] = []
    for h in _hostapi_order(names, platform):
        idx = hostapis[h].get(default_key, -1)
        if idx is not None and idx >= 0 and idx in usable:
            out.append(choice(idx))
    if not out:
        out = [choice(i) for i in usable[:1]]
    return out


def _hostapi_order(names: list[str], platform: str) -> list[int]:
    if platform.startswith("win"):
        pref = [names.index(n) for n in HOSTAPI_PREFERENCE_WINDOWS if n in names]
        return pref + [i for i in range(len(names)) if i not in pref]
    return list(range(len(names)))


def device_table(sd) -> str:
    names = _hostapi_names(sd)
    lines = ["Audio devices (index, host API, in/out channels, default rate, name):"]
    for i, d in enumerate(sd.query_devices()):
        lines.append(f"  {i:>3}  {names[d['hostapi']]:<20} in {d['max_input_channels']:>2} / out {d['max_output_channels']:>2}"
                     f"  {int(d['default_samplerate']):>6} Hz  {d['name']}")
    lines.append("")
    lines.append("Pick one with --output-device / --input-device using its index or part of its name,")
    lines.append('for example:  rtlab talk --output-device "Headphones" --input-device "Microphone"')
    lines.append("Prefer a 'Windows WASAPI' entry when there is one.")
    return "\n".join(lines)


def _channel_options(max_ch: int) -> list[int]:
    # WASAPI shared mode often only accepts the device's native channel count
    # (e.g. 4 for a mic array, 6 for some speakers), so try that first.
    opts = []
    for c in (max_ch, 2, 1):
        if 1 <= c <= max_ch and c not in opts:
            opts.append(c)
    return opts


def _extra_settings(sd, hostapi: str):
    if hostapi == "Windows WASAPI" and hasattr(sd, "WasapiSettings"):
        try:
            return sd.WasapiSettings(auto_convert=True)  # let Windows convert rate/channels if needed
        except TypeError:  # older sounddevice without auto_convert
            return None
    return None


def open_stream(sd, kind: str, wanted, callback_factory, blocksize_s: float = 0.02, platform: str = sys.platform):
    """Try each candidate device, with its native channel count first, until
    one opens. ``callback_factory(choice)`` returns the PortAudio callback for
    that device's rate and channel count. Returns (started stream, choice)."""
    errors = []
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    devices = list(sd.query_devices())
    cls = sd.InputStream if kind == "input" else sd.OutputStream
    for c in candidates(sd, kind, wanted, platform):
        for ch in _channel_options(int(devices[c.index][key])):
            attempt = DeviceChoice(c.index, c.name, c.hostapi, c.samplerate, ch)
            extra = _extra_settings(sd, c.hostapi)
            try:
                stream = cls(device=c.index, samplerate=c.samplerate, channels=ch, dtype="float32",
                             blocksize=max(1, int(c.samplerate * blocksize_s)),
                             callback=callback_factory(attempt), extra_settings=extra)
                stream.start()
                return stream, attempt
            except Exception as e:  # noqa: BLE001 - try the next option
                errors.append(f"  [{c.index}] {c.hostapi} / {c.name} @ {c.samplerate} Hz x{ch}: {e}")
    raise AudioDeviceError(f"could not open an {kind} device. Tried:\n" + "\n".join(errors) + "\n\n" + device_table(sd))
