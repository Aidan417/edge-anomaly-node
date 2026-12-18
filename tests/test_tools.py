"""Tests for the phase-2 tooling (no dataset, board or TensorFlow needed)."""
import io
import struct

import numpy as np

from ml.custom import config_header, split_healthy
from ml.data import WINDOW
from tools.record_serial import MAGIC, read_frames


class FakeSerial(io.BytesIO):
    """Returns the stream in awkward small chunks, like a real port."""

    def read(self, n=-1):
        return super().read(min(n, 7))


def frame(samples):
    return MAGIC + struct.pack("<H", len(samples)) + np.asarray(samples, "<i2").tobytes()


def test_read_frames_skips_log_text_and_reassembles_chunks():
    a, b = np.arange(256, dtype=np.int16), -np.arange(256, dtype=np.int16)
    stream = FakeSerial(b"I (312) ean: boot log line\r\n" + frame(a) + b"noise" + frame(b))
    blocks = list(read_frames(stream, 512))
    assert len(blocks) == 2
    assert np.array_equal(np.frombuffer(blocks[0], "<i2"), a)
    assert np.array_equal(np.frombuffer(blocks[1], "<i2"), b)


def test_split_healthy_is_in_time_and_normalised():
    x = np.random.default_rng(0).normal(size=20_000).astype(np.float32)
    train, val, test = split_healthy([x])
    assert train.shape[1] == val.shape[1] == test.shape[1] == WINDOW
    # 60 / 20 / 20 in time: validation and test use non-overlapping windows
    assert len(val) == (4_000 - WINDOW) // WINDOW + 1
    assert np.allclose(train.mean(axis=1), 0, atol=1e-5)
    assert np.allclose(test.std(axis=1), 1, atol=1e-4)


def test_config_header_has_what_the_firmware_includes():
    h = config_header(12000, 0.123456)
    for name in ("MODEL_SAMPLE_RATE_HZ 12000", "MODEL_THRESHOLD 0.123456f", "MODEL_NAME", "MODEL_IS_CWRU 0"):
        assert name in h
