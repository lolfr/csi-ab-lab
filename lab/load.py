#!/usr/bin/env python3
"""load.py — Étage A : .bin -> séries d'amplitude par sous-porteuse (+ cache).

Parse chaque datagramme via proto/csi_packet.py (contrat figé, on ne réimplémente PAS).
Sortie : matrice A (n_frames, n_sub) = amplitude sqrt(I²+Q²), local_ts déballé (µs),
arrival_us (diag), rssi. Cache pickle (clé = session + version).

Selftest : `python3 load.py --selftest` (génère un .bin synthétique, le charge, vérifie).
"""
from __future__ import annotations

import os
import pickle
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "proto"))
import csi_packet as cp  # noqa: E402

REC_HDR = struct.Struct("<QH")               # arrival_us u64, len u16 (cf collector.py)
CACHE_DIR = os.environ.get("CSI_CACHE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache"))
LOAD_VERSION = "A1"


def _unwrap_u32_us(vals: np.ndarray) -> np.ndarray:
    """Déballe un compteur uint32 (µs, wrap ~71 min) en int64 monotone croissant."""
    out = np.empty(len(vals), dtype=np.int64)
    offset = 0
    prev = None
    for i, v in enumerate(int(x) for x in vals):
        if prev is not None and v < prev - (1 << 31):   # saut négatif franc = wrap
            offset += (1 << 32)
        out[i] = v + offset
        prev = v
    return out


def _cache_path(path: str) -> str:
    st = os.stat(path)
    key = f"{os.path.basename(path)}_{int(st.st_size)}_{int(st.st_mtime)}_{LOAD_VERSION}"
    return os.path.join(CACHE_DIR, key + ".load.pkl")


def load_bin(path: str, use_cache: bool = True) -> dict:
    """.bin -> dict {A, local_ts, arrival_us, n_sub, rssi, path, n_frames}."""
    cp_path = _cache_path(path)
    if use_cache and os.path.exists(cp_path):
        with open(cp_path, "rb") as f:
            return pickle.load(f)

    data = open(path, "rb").read()
    amps, lts, arr, rss = [], [], [], []
    off = 0
    n_sub0 = None
    while off + REC_HDR.size <= len(data):
        a, ln = REC_HDR.unpack_from(data, off)
        off += REC_HDR.size
        dg = data[off:off + ln]
        off += ln
        if len(dg) < ln:
            break
        try:
            fr = cp.parse_frame(dg)
        except ValueError:
            continue
        if n_sub0 is None:
            n_sub0 = fr.n_sub
        if fr.n_sub != n_sub0:
            continue                                   # ignore frames de taille différente
        iq = np.frombuffer(fr.iq, dtype=np.int8).astype(np.float64)
        amps.append(np.hypot(iq[0::2], iq[1::2]))      # amplitude par sous-porteuse
        lts.append(fr.local_timestamp)
        arr.append(a)
        rss.append(fr.rssi)

    A = np.asarray(amps, dtype=np.float64)
    out = {
        "A": A,
        "local_ts": _unwrap_u32_us(np.asarray(lts, dtype=np.int64)) if lts else np.array([], dtype=np.int64),
        "arrival_us": np.asarray(arr, dtype=np.int64),
        "rssi": np.asarray(rss, dtype=np.int64),
        "n_sub": n_sub0,
        "n_frames": A.shape[0],
        "path": path,
    }
    os.makedirs(CACHE_DIR, exist_ok=True)
    with open(cp_path, "wb") as f:
        pickle.dump(out, f)
    return out


def _selftest() -> int:
    import tempfile
    import math
    d = tempfile.mkdtemp(prefix="csi_load_")
    path = os.path.join(d, "synth.bin")
    N, N_SUB = 500, 64
    with open(path, "wb") as f:
        for t in range(N):
            iq = bytearray(N_SUB * 2)
            for k in range(N_SUB):
                amp = 10 + (k % 7) + 2 * math.sin(t / 20.0)
                iq[2 * k] = round(amp * math.cos(k)) & 0xFF
                iq[2 * k + 1] = round(amp * math.sin(k)) & 0xFF
            fr = cp.CsiFrame(seq=t, local_timestamp=(t * 20000) & 0xFFFFFFFF,
                             rssi=-60, n_sub=N_SUB, send_freq=20, iq=bytes(iq))
            dg = cp.pack_frame(fr)
            f.write(REC_HDR.pack(t * 50000, len(dg)))
            f.write(dg)
    r = load_bin(path, use_cache=False)
    ok = True
    ok &= r["n_frames"] == N
    ok &= r["A"].shape == (N, N_SUB)
    ok &= not np.isnan(r["A"]).any()
    ok &= bool(np.all(np.diff(r["local_ts"]) > 0))     # strictement croissant après déballage
    # test du déballage de wrap : forge des local_ts qui wrappent
    wrapped = np.array([(2**32 - 100 + i) % (2**32) for i in range(200)], dtype=np.int64)
    uw = _unwrap_u32_us(wrapped)
    ok &= bool(np.all(np.diff(uw) == 1))               # +1 partout, wrap absorbé
    print("=== GATE A (load) ===")
    print(f"n_frames={r['n_frames']} A.shape={r['A'].shape} n_sub={r['n_sub']} "
          f"local_ts croissant={bool(np.all(np.diff(r['local_ts'])>0))} NaN={bool(np.isnan(r['A']).any())} "
          f"unwrap_ok={bool(np.all(np.diff(uw)==1))}")
    print("✅ Gate A OK" if ok else "❌ Gate A FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    for p in sys.argv[1:]:
        r = load_bin(p)
        print(f"{p}: n_frames={r['n_frames']} n_sub={r['n_sub']} "
              f"durée={ (r['local_ts'][-1]-r['local_ts'][0])/1e6:.1f}s")
