"""Record the firmware's CAPTURE stream to a WAV file.

    pip install pyserial
    python -m tools.record_serial --port COM5 --seconds 60 data/custom/healthy/fan_01.wav

Flash the firmware in CAPTURE mode first. It sends frames of
"EAN1" | uint16 sample count (little-endian) | int16 samples over the board's
native USB port; anything between frames (boot log lines) is skipped.
The sample rate is the model's (12 kHz for the default build).
"""
from __future__ import annotations

import argparse
import struct
import wave
from pathlib import Path

MAGIC = b"EAN1"


def read_frames(stream, n_samples: int):
    """Yield int16 sample blocks from the byte stream until n_samples are read."""
    buf = bytearray()
    got = 0
    while got < n_samples:
        chunk = stream.read(4096)
        if not chunk:
            continue
        buf += chunk
        while True:
            i = buf.find(MAGIC)
            if i < 0:
                del buf[:-3]  # keep a possible partial magic
                break
            if len(buf) < i + 6:
                del buf[:i]
                break
            (n,) = struct.unpack_from("<H", buf, i + 4)
            end = i + 6 + 2 * n
            if len(buf) < end:
                del buf[:i]
                break
            block = bytes(buf[i + 6:end])
            del buf[:end]
            got += n
            yield block


def record(port: str, seconds: float, out: Path, rate: int = 12000, baud: int = 115200) -> int:
    import serial  # pyserial; the native USB port ignores the baud rate

    n_samples = int(seconds * rate)
    out.parent.mkdir(parents=True, exist_ok=True)
    with serial.Serial(port, baud, timeout=1) as ser, wave.open(str(out), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        written = 0
        for block in read_frames(ser, n_samples):
            wav.writeframes(block)
            written += len(block) // 2
            print(f"\r{written / rate:6.1f} / {seconds:.0f} s", end="", flush=True)
    print(f"\nsaved {written} samples to {out}")
    return written


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path, help="output .wav, e.g. data/custom/healthy/fan_01.wav")
    p.add_argument("--port", required=True, help="serial port, e.g. COM5 or /dev/ttyACM0")
    p.add_argument("--seconds", type=float, default=60)
    p.add_argument("--rate", type=int, default=12000, help="must match the firmware (MODEL_SAMPLE_RATE_HZ)")
    a = p.parse_args()
    record(a.port, a.seconds, a.out, a.rate)
