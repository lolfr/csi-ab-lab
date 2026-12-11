#!/usr/bin/env python3
"""viewer.py — quick look at raw-CSI amplitude (terminal sparklines).

Reads a session .bin (see collector.py), computes the amplitude sqrt(I²+Q²) per
subcarrier, and draws sparklines for the N most ACTIVE subcarriers (highest
variance) or those given with --sub. Read by eye: flat = empty room, wiggly = motion.

Zero dependencies (stdlib only) -> runs as-is on a Raspberry Pi.

Usage:
    python3 viewer.py samples/synthetic_100hz_faults.bin
    python3 viewer.py <file.bin> --sub 8,22,42,56 --width 70
    python3 viewer.py --selftest          # synthetic flat -> wiggle signal
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "proto"))
import csi_packet as cp  # noqa: E402

REC_HDR = struct.Struct("<QH")          # arrival_us, len  (cf collector.py)
BLOCKS = "▁▂▃▄▅▆▇█"


def read_frames(path: str):
    """(arrival_us, CsiFrame) list from a .bin. Tolerates a file still being written."""
    with open(path, "rb") as f:
        buf = f.read()
    off, out = 0, []
    while off + REC_HDR.size <= len(buf):
        arrival_us, ln = REC_HDR.unpack_from(buf, off)
        off += REC_HDR.size
        dg = buf[off:off + ln]
        off += ln
        if len(dg) < ln:                # truncated record (live capture) -> clean stop
            break
        try:
            out.append((arrival_us, cp.parse_frame(dg)))
        except ValueError:
            continue
    return out


def amplitude_series(frames):
    """list per subcarrier of amplitudes. iq is signed int8, amplitude = hypot(I,Q)."""
    n_sub = frames[0][1].n_sub
    series = [[] for _ in range(n_sub)]
    for _, fr in frames:
        iq = fr.iq
        for k in range(fr.n_sub):
            i = iq[2 * k]
            q = iq[2 * k + 1]
            if i >= 128:
                i -= 256
            if q >= 128:
                q -= 256
            series[k].append(math.hypot(i, q))
    return series


def _mean(v):
    return sum(v) / len(v) if v else 0.0


def _std(v):
    if not v:
        return 0.0
    m = _mean(v)
    return (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5


def sparkline(vals, width=64):
    if not vals:
        return ""
    if len(vals) > width:                # downsample: mean per bucket
        n = len(vals)
        ds = []
        for i in range(width):
            a, b = int(i * n / width), int((i + 1) * n / width)
            seg = vals[a:b] if b > a else [vals[min(a, n - 1)]]
            ds.append(sum(seg) / len(seg))
        vals = ds
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    return "".join(BLOCKS[min(7, int((v - lo) / rng * 7.999))] for v in vals)


def render(path: str, subs=None, width=64) -> dict:
    frames = read_frames(path)
    if not frames:
        print(f"[viewer] no readable frame in {path}")
        return {}
    series = amplitude_series(frames)
    n_sub = len(series)
    fr0, frN = frames[0][1], frames[-1][1]
    span_s = (frames[-1][0] - frames[0][0]) / 1e6 or 1e-9
    fps = (len(frames) - 1) / span_s

    print(f"[viewer] {os.path.basename(path)}  frames={len(frames)}  n_sub={n_sub}  "
          f"duration={span_s:.1f}s  fps_measured~{fps:.1f}  freq_nominal={frN.send_freq}")

    # selection: explicit --sub, else auto = top variance (skipping dead bins)
    stds = [_std(s) for s in series]
    if subs is None:
        live = [k for k in range(n_sub) if _mean(series[k]) > 2.0]
        subs = sorted(live, key=lambda k: stds[k], reverse=True)[:4]
        subs.sort()
        print(f"[viewer] auto: 4 most active subcarriers -> {subs}")

    print(f"[viewer] {'sc':>3} {'mean':>6} {'sigma':>9}  sparkline (amplitude over time)")
    for k in subs:
        print(f"[viewer] {k:>3} {_mean(series[k]):>6.1f} {stds[k]:>9.2f}  "
              f"{sparkline(series[k], width)}")
    print("[viewer] reading: low sigma + flat trace = empty; high sigma + wavy trace = motion.")
    return {"frames": len(frames), "n_sub": n_sub, "fps": fps,
            "subs": subs, "stds": [stds[k] for k in subs], "series": series}


def _selftest():
    """Generate a synthetic .bin: 200 'empty' frames (near-constant amplitude) then
    200 'walking' frames (amplitude oscillating on a few subcarriers). Render the
    sparklines and check sigma(walk) >> sigma(empty) on the active subcarriers."""
    import tempfile

    path = os.path.join(tempfile.mkdtemp(prefix="csi_view_"), "synth_flat_then_wiggle.bin")
    N_SUB = 64
    HALF = 200
    ACTIVE = [8, 22, 42, 56]            # subcarriers where the "motion" appears
    # deterministic noise without `random` (tiny LCG)
    s = 0x2545F491

    def nz(scale):                      # centred pseudo-random noise
        nonlocal s
        s = (s * 1103515245 + 12345) & 0x7FFFFFFF
        return ((s / 0x7FFFFFFF) - 0.5) * 2 * scale

    base = [12 + (k * 37) % 30 for k in range(N_SUB)]   # base amplitude per subcarrier
    phase = [(k * 0.7) % (2 * math.pi) for k in range(N_SUB)]

    with open(path, "wb") as f:
        seq = 0
        for t in range(2 * HALF):
            walking = t >= HALF
            iq = bytearray(N_SUB * 2)
            for k in range(N_SUB):
                A = base[k] + nz(0.8)                    # empty: almost flat
                if walking and k in ACTIVE:
                    A += 18 * math.sin(2 * math.pi * 0.4 * (t - HALF) / 50.0)  # ~0.4 Hz
                A = max(0, A)
                I = max(-127, min(127, round(A * math.cos(phase[k]))))
                Q = max(-127, min(127, round(A * math.sin(phase[k]))))
                iq[2 * k] = I & 0xFF
                iq[2 * k + 1] = Q & 0xFF
            fr = cp.CsiFrame(seq=seq, local_timestamp=t * 10000, rssi=-55,
                             n_sub=N_SUB, send_freq=100, iq=bytes(iq))
            dg = cp.pack_frame(fr)
            f.write(REC_HDR.pack(t * 10000, len(dg)))
            f.write(dg)
            seq += 1

    print("=== synthetic render (empty -> walking) ===")
    res = render(path, width=64)
    # gate: on active subcarriers, sigma of 2nd half >> 1st half
    ok = True
    print("\n=== viewer gate ===")
    for k in ACTIVE:
        ser = res["series"][k]
        s_empty = _std(ser[:HALF])
        s_walk = _std(ser[HALF:])
        good = s_walk > 3 * max(s_empty, 0.3)
        ok = ok and good
        print(f"  sc{k:>3}: sigma_empty={s_empty:5.2f}  sigma_walk={s_walk:5.2f}  "
              f"({'ok' if good else 'FAIL'}: walk >> empty)")
    print("OK: viewer separates flat from wiggly" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bin", nargs="?", help="session .bin file")
    ap.add_argument("--sub", help="subcarriers e.g. 8,22,42,56 (default: auto top-variance)")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(_selftest())
    if not a.bin:
        ap.error("give a .bin file (or --selftest)")
    subs = [int(x) for x in a.sub.split(",")] if a.sub else None
    render(a.bin, subs, a.width)
