import numpy as np
import pytest

av = pytest.importorskip("av")

from cueforge.audio import decode_mono, rekordbox_time_offset


def _write(path, codec, rate=44100, seconds=1.0):
    c = av.open(str(path), "w")
    s = c.add_stream(codec, rate=rate)
    s.layout = "mono"
    t = np.arange(int(rate * seconds)) / rate
    y = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    frame_size = s.codec_context.frame_size or 1152
    for i in range(0, len(y), frame_size):
        fr = av.AudioFrame.from_ndarray(y[None, i:i + frame_size], format="fltp", layout="mono")
        fr.sample_rate = rate
        for pkt in s.encode(fr):
            c.mux(pkt)
    for pkt in s.encode(None):
        c.mux(pkt)
    c.close()


def test_m4a_without_priming_edit(tmp_path):
    p = tmp_path / "x.m4a"
    _write(p, "aac")          # PyAV's muxer writes an edit list starting at 0
    assert rekordbox_time_offset(p) == 0.0
    y = decode_mono(p, 22050)
    assert abs(len(y) / 22050 - 1.0) < 0.05


def test_m4a_edit_list_offset(tmp_path):
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg CLI not available")
    p = tmp_path / "y.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=f=440:d=1", "-c:a", "aac", str(p)], check=True)
    off = rekordbox_time_offset(p)
    assert off == pytest.approx(1024 / 44100, abs=1e-4)   # FFmpeg's AAC encoder primes 1024 samples


def test_non_mp4_has_no_offset(tmp_path):
    p = tmp_path / "x.wav"
    _write(p, "pcm_s16le")
    assert rekordbox_time_offset(p) == 0.0
    assert rekordbox_time_offset(tmp_path / "missing.m4a") == 0.0
