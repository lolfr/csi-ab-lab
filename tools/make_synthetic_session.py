#!/usr/bin/env python3
"""make_synthetic_session.py — build a raw-CSI session file with KNOWN faults.

Writes the collector's `.bin` format (proto/FORMAT.md). Everything is
deterministic (seeded), so tests can assert exact counts:

  --drop 10,11,50        sequence numbers never "received"  -> lost
  --corrupt 30,90        records replaced by unparsable datagrams -> bad
                         (alternating bad magic / truncated IQ / short header)
  --stall 200:300        at frame index 200, delay arrival by 300 ms (AP<->ESP freeze)
  --jitter-ms 1.5        gaussian arrival jitter (sigma, ms), clipped to keep order
  --motion-from 600      amplitude wiggles on a few subcarriers from that frame on

Example (the file shipped in samples/):
    python3 tools/make_synthetic_session.py samples/synthetic_100hz_faults.bin \\
        --frames 1000 --rate 100 --drop 100,101,102,500 --corrupt 250,750 \\
        --stall 400:300 --jitter-ms 1.0 --motion-from 600
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "proto"))
import csi_packet as cp  # noqa: E402

REC_HDR = struct.Struct("<QH")
N_SUB = 64
ACTIVE = (8, 22, 42, 56)   # subcarriers where synthetic "motion" appears


def _iq(t: int, rng: random.Random, moving: bool) -> bytes:
    iq = bytearray(N_SUB * 2)
    for k in range(N_SUB):
        if k in (0, 1, 2, 32, 61, 62, 63):          # null / guard bins: ~0 amplitude
            amp = 0.0
        else:
            amp = 12 + (k * 37) % 30 + rng.gauss(0, 0.8)
            if moving and k in ACTIVE:
                amp += 18 * math.sin(2 * math.pi * 0.4 * t / 50.0)
        amp = max(0.0, amp)
        ph = (k * 0.7) % (2 * math.pi)
        iq[2 * k] = max(-127, min(127, round(amp * math.cos(ph)))) & 0xFF
        iq[2 * k + 1] = max(-127, min(127, round(amp * math.sin(ph)))) & 0xFF
    return bytes(iq)


def _corrupt(kind: int, good: bytes) -> bytes:
    if kind == 0:
        return b"BAD!" + good[4:]                 # wrong magic
    if kind == 1:
        return good[:cp.HDR_SIZE + 10]            # truncated IQ payload
    return good[:9]                               # shorter than the header


def build(path: str, frames: int = 1000, rate: int = 100, drop=(), corrupt=(),
          stalls=None, jitter_ms: float = 0.0, motion_from: int | None = None,
          seed: int = 1, start_seq: int = 0) -> dict:
    """Write the file; return the ground truth the analyser must find."""
    rng = random.Random(seed)
    drop, corrupt, stalls = set(drop), set(corrupt), dict(stalls or {})
    period_us = int(1e6 / rate)
    t_us = 1_000_000                       # arbitrary monotonic origin
    seq = start_seq
    written = n_bad = 0
    delay_us = 0
    with open(path, "wb") as f:
        for i in range(frames):
            esp_ts = (i * period_us) & 0xFFFFFFFF
            if i in stalls:
                delay_us += int(stalls[i] * 1000)
            if seq in drop:                # emitted by the ESP, never received
                seq += 1
                continue
            fr = cp.CsiFrame(seq=seq & 0xFFFFFFFF, local_timestamp=esp_ts, rssi=-55, n_sub=N_SUB,
                             send_freq=rate, iq=_iq(i, rng, motion_from is not None and i >= motion_from))
            dg = cp.pack_frame(fr)
            if i in corrupt:
                dg = _corrupt(n_bad % 3, dg)
                n_bad += 1
            jit = int(max(-0.45 * period_us, min(0.45 * period_us, rng.gauss(0, jitter_ms * 1000)))) if jitter_ms else 0
            arrival = t_us + i * period_us + delay_us + jit
            f.write(REC_HDR.pack(arrival, len(dg)))
            f.write(dg)
            written += 1
            seq += 1
    # A corrupt datagram consumes a sequence number without delivering a valid frame,
    # so it ALSO shows up as a sequence gap: seq_gaps = network drops + corrupt records.
    truth = {"records": written, "good": written - n_bad, "bad": n_bad,
             "dropped": len(drop), "seq_gaps": len(drop) + n_bad,
             "rate_hz": rate, "frames_emitted": frames}
    return truth


def _ints(s):
    return [int(x) for x in s.split(",") if x.strip()] if s else []


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, default=1000)
    ap.add_argument("--rate", type=int, default=100)
    ap.add_argument("--drop", default="")
    ap.add_argument("--corrupt", default="")
    ap.add_argument("--stall", action="append", default=[], help="index:ms (repeatable)")
    ap.add_argument("--jitter-ms", type=float, default=0.0)
    ap.add_argument("--motion-from", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    stalls = {int(x.split(":")[0]): float(x.split(":")[1]) for x in a.stall}
    truth = build(a.out, a.frames, a.rate, _ints(a.drop), _ints(a.corrupt), stalls,
                  a.jitter_ms, a.motion_from, a.seed)
    with open(os.path.splitext(a.out)[0] + ".truth.json", "w") as f:
        json.dump(truth, f, indent=2)
    print(json.dumps(truth))
