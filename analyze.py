#!/usr/bin/env python3
"""analyze.py — offline stream diagnostics of a recorded raw-CSI session.

Replays a `.bin` session file (format in proto/FORMAT.md) through the SAME
accounting code as the live collector (flowstats.py) and reports, per window of
receiver time and for the whole session:

  * frames, lost (sequence gaps), bad (unparsable datagrams), loss %
  * achieved fps vs the nominal rate announced in each frame (`send_freq`)
  * inter-arrival jitter: mean, sigma and max, in ms
  * stalls: inter-arrival gaps longer than `--stall-ms` (default 100 ms)

The collector only writes datagrams that parse, so `bad` is normally 0 on its own
files; the analyser still counts unparsable records, which lets it validate raw
captures from other tools and the synthetic fixtures used by the tests.

Usage:
    python3 analyze.py samples/synthetic_100hz_faults.bin
    python3 analyze.py session.bin --window 5 --json report.json
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from flowstats import SourceStats  # noqa: E402

REC_HDR = struct.Struct("<QH")  # arrival_us u64, len u16


def read_records(path: str):
    """Yield (arrival_us, datagram). A truncated trailing record (live capture) ends the read."""
    with open(path, "rb") as f:
        buf = f.read()
    off = 0
    while off + REC_HDR.size <= len(buf):
        arrival_us, ln = REC_HDR.unpack_from(buf, off)
        off += REC_HDR.size
        dg = buf[off:off + ln]
        off += ln
        if len(dg) < ln:
            break
        yield arrival_us, dg


def analyze(path: str, window_s: float = 1.0, stall_ms: float = 100.0) -> dict:
    """Return {"windows": [...], "summary": {...}} for a session file."""
    st = SourceStats()                   # cumulative + per-window accumulators
    whole_n = 0
    whole_sum = whole_sumsq = whole_max = 0.0
    stalls = 0
    prev_arr = None
    windows = []
    win_start = None
    t_first = t_last = None
    freqs = set()
    prev_cum = {"lost": 0, "bad": 0}

    def close_window(t_end_us):
        dt = (t_end_us - win_start) / 1e6
        snap = st.window_snapshot(dt if dt > 0 else window_s)
        snap["t_s"] = round((win_start - t_first) / 1e6, 3)
        # per-window deltas (the snapshot's lost/bad/frames are cumulative)
        snap["win_lost"] = snap["lost"] - prev_cum["lost"]
        snap["win_bad"] = snap["bad"] - prev_cum["bad"]
        prev_cum.update(lost=snap["lost"], bad=snap["bad"])
        windows.append(snap)

    for arrival_us, dg in read_records(path):
        if t_first is None:
            t_first = win_start = arrival_us
        while arrival_us - win_start >= window_s * 1e6:
            close_window(win_start + int(window_s * 1e6))
            win_start += int(window_s * 1e6)
        fr = st.ingest(dg, arrival_us)
        if fr is None:
            continue
        freqs.add(fr.send_freq)
        if prev_arr is not None:
            ia = (arrival_us - prev_arr) / 1000.0
            whole_n += 1
            whole_sum += ia
            whole_sumsq += ia * ia
            whole_max = max(whole_max, ia)
            if ia > stall_ms:
                stalls += 1
        prev_arr = arrival_us
        t_last = arrival_us

    if t_first is None:
        return {"windows": [], "summary": {"frames": 0, "lost": 0, "bad": st.bad}}
    if st.win_frames or st.bad:
        close_window(max(t_last or t_first, win_start) + 1)

    span_s = ((t_last or t_first) - t_first) / 1e6
    mean = whole_sum / whole_n if whole_n else 0.0
    var = whole_sumsq / whole_n - mean * mean if whole_n else 0.0
    summary = {
        "file": os.path.basename(path),
        "frames": st.frames, "lost": st.lost, "bad": st.bad,
        "loss_pct": round(st.loss_pct, 3),
        "duration_s": round(span_s, 3),
        "fps_measured": round((st.frames - 1) / span_s, 2) if span_s > 0 else 0.0,
        "send_freq_nominal": sorted(f for f in freqs if f is not None),
        "jitter_mean_ms": round(mean, 3),
        "jitter_sd_ms": round(var ** 0.5 if var > 0 else 0.0, 3),
        "jitter_max_ms": round(whole_max, 3),
        "stalls": stalls, "stall_threshold_ms": stall_ms,
        "seq_resets": st.resets,
    }
    return {"windows": windows, "summary": summary}


def _print(rep: dict) -> None:
    s = rep["summary"]
    print(f"[analyze] {s.get('file', '?')}  {s['frames']} frames  lost={s['lost']}  bad={s['bad']}  "
          f"loss={s.get('loss_pct', 0)}%")
    if not s["frames"]:
        return
    print(f"[analyze] duration={s['duration_s']} s  fps={s['fps_measured']} (nominal {s['send_freq_nominal']} Hz)  "
          f"jitter={s['jitter_mean_ms']}±{s['jitter_sd_ms']} ms  max={s['jitter_max_ms']} ms  "
          f"stalls>{s['stall_threshold_ms']:.0f}ms={s['stalls']}")
    print(f"[analyze] {'t':>7} {'fps':>7} {'lost':>6} {'bad':>5} {'jit_ms':>7} {'sd':>6} {'max':>7}")
    for w in rep["windows"]:
        print(f"[analyze] {w['t_s']:7.1f} {w['fps']:7.1f} {w['win_lost']:6d} {w['win_bad']:5d} "
              f"{w['jitter_ms']:7.2f} {w['jitter_sd']:6.2f} {w['jitter_max']:7.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("bin")
    ap.add_argument("--window", type=float, default=1.0, help="window length in seconds (default 1)")
    ap.add_argument("--stall-ms", type=float, default=100.0)
    ap.add_argument("--json", help="also write the report as JSON")
    a = ap.parse_args()
    rep = analyze(a.bin, a.window, a.stall_ms)
    _print(rep)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=2)
