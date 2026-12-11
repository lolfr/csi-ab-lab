import json
import os
import struct

import pytest

from analyze import analyze
from make_synthetic_session import build

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_known_faults_are_found(tmp_path):
    p = tmp_path / "s.bin"
    truth = build(str(p), frames=1000, rate=100, drop=[100, 101, 102, 500], corrupt=[250, 750, 900],
                  stalls={400: 300}, jitter_ms=1.0, motion_from=600)
    s = analyze(str(p), window_s=1.0, stall_ms=100)["summary"]
    assert s["bad"] == truth["bad"] == 3
    assert s["lost"] == truth["seq_gaps"] == 7        # 4 network drops + 3 corrupt records
    assert s["frames"] == truth["good"]
    assert s["stalls"] == 1
    assert 300 <= s["jitter_max_ms"] <= 315           # the 300 ms freeze, plus jitter
    assert s["send_freq_nominal"] == [100]


def test_clean_stream_has_ideal_figures(tmp_path):
    p = tmp_path / "clean.bin"
    build(str(p), frames=500, rate=50)
    s = analyze(str(p))["summary"]
    assert (s["lost"], s["bad"], s["stalls"]) == (0, 0, 0)
    assert s["jitter_mean_ms"] == pytest.approx(20.0) and s["jitter_sd_ms"] == pytest.approx(0.0, abs=1e-6)
    assert s["fps_measured"] == pytest.approx(50.0)


@pytest.mark.parametrize("rate", [20, 50, 100])
def test_rate_sweep_fps_and_period(tmp_path, rate):
    p = tmp_path / f"r{rate}.bin"
    build(str(p), frames=rate * 5, rate=rate, jitter_ms=0.5)
    s = analyze(str(p))["summary"]
    assert s["fps_measured"] == pytest.approx(rate, rel=0.02)
    assert s["jitter_mean_ms"] == pytest.approx(1000 / rate, rel=0.02)


def test_window_deltas_add_up_to_totals(tmp_path):
    p = tmp_path / "w.bin"
    build(str(p), frames=1000, rate=100, drop=[5, 250, 251, 777], corrupt=[333, 900])
    rep = analyze(str(p), window_s=1.0)
    assert sum(w["win_lost"] for w in rep["windows"]) == rep["summary"]["lost"] == 6
    assert sum(w["win_bad"] for w in rep["windows"]) == rep["summary"]["bad"] == 2


def test_truncated_trailing_record_is_ignored(tmp_path):
    p = tmp_path / "t.bin"
    build(str(p), frames=100, rate=100)
    with open(p, "ab") as f:
        f.write(struct.pack("<QH", 99_999_999, 144) + b"\x00" * 20)   # cut mid-record
    s = analyze(str(p))["summary"]
    assert s["frames"] == 100 and s["bad"] == 0


def test_shipped_sample_matches_its_truth_file():
    base = os.path.join(ROOT, "samples", "synthetic_100hz_faults")
    truth = json.load(open(base + ".truth.json"))
    s = analyze(base + ".bin")["summary"]
    assert (s["lost"], s["bad"], s["frames"]) == (truth["seq_gaps"], truth["bad"], truth["good"])
