"""flowstats.py — per-source accounting of a raw-CSI UDP stream.

This is the measurement core shared by the live collector (`collector.py`) and the
offline replay analyser (`analyze.py`). It is pure: no socket, no clock. Every
datagram is fed with its arrival time, so the same logic runs live or on a file.

Two failure modes, two counters — they point at opposite ends of the chain:

  * `lost` — sequence gaps. The ESP numbers every frame it emits; a jump from
    seq N to N+k means k-1 frames left the sender and never reached us
    (radio/AP/UDP/socket-buffer loss).
  * `bad`  — datagrams that arrived but do not parse (wrong magic, short header,
    truncated IQ payload). That is a firmware or format bug, not a network loss.

  A corrupt datagram also consumes a sequence number without delivering a valid
  frame, so it shows up in BOTH counters: `lost` counts every sequence number that
  never arrived intact, and `lost - bad` bounds the pure network loss.

Inter-arrival jitter is measured on the receiver's MONOTONIC clock, never on wall
time (an NTP step would otherwise show up as a fake jitter spike). The ESP's own
`local_timestamp` travels inside the datagram and is kept for resampling: two
clocks, deliberately separate.

Jitter statistics (mean, sigma, max of inter-arrival, in ms) and fps / KB/s are
accumulated over a reporting window and reset by `window_snapshot()` — the
collector closes one window per stats period (1 s by default) and the dashboard
plots the last 60 windows.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "proto"))
import csi_packet as cp  # noqa: E402

# A forward jump larger than this is treated as a sender reboot / counter reset,
# not as a loss.
MAX_PLAUSIBLE_GAP = 1_000_000
# A frame up to this many sequence numbers BEHIND the high-water mark is a
# duplicate or a reordered datagram, not a new stream.
REORDER_WINDOW = 1_000


@dataclass
class SourceStats:
    """Cumulative counters + current-window accumulators for ONE source (ip, port)."""

    frames: int = 0
    lost: int = 0
    bad: int = 0
    bytes: int = 0
    last_seq: int | None = None
    last_arr_us: int | None = None
    # current window
    win_frames: int = 0
    win_bytes: int = 0
    ia_sum: float = 0.0
    ia_sumsq: float = 0.0
    ia_n: int = 0
    ia_max: float = 0.0
    # last seen header fields
    n_sub: int | None = None
    send_freq: int | None = None
    rssi: int | None = None
    resets: int = 0          # implausible forward jumps (sender reboot)

    def ingest(self, datagram: bytes, arrival_us: int) -> cp.CsiFrame | None:
        """Account one datagram. Returns the parsed frame, or None if it is `bad`."""
        try:
            fr = cp.parse_frame(datagram)
        except ValueError:
            self.bad += 1          # unreadable = firmware/format bug, NOT a network loss
            return None

        # inter-arrival ("ping" of the stream), in ms, on good frames only
        if self.last_arr_us is not None:
            ia = (arrival_us - self.last_arr_us) / 1000.0
            self.ia_sum += ia
            self.ia_sumsq += ia * ia
            self.ia_n += 1
            if ia > self.ia_max:
                self.ia_max = ia
        self.last_arr_us = arrival_us

        advance = True
        if self.last_seq is not None:
            gap = (fr.seq - self.last_seq - 1) & 0xFFFFFFFF
            back = (self.last_seq - fr.seq) & 0xFFFFFFFF      # 0 = duplicate
            if 0 < gap < MAX_PLAUSIBLE_GAP:
                self.lost += gap
            elif back <= REORDER_WINDOW:
                # duplicate or late (reordered) frame: keep the high-water mark,
                # otherwise the NEXT in-order frame would be seen as a fake gap
                advance = False
            elif gap >= MAX_PLAUSIBLE_GAP:
                self.resets += 1   # far jump either way = counter restarted (sender reboot)
        if advance:
            self.last_seq = fr.seq

        self.frames += 1
        self.bytes += len(datagram)
        self.win_frames += 1
        self.win_bytes += len(datagram)
        self.send_freq = fr.send_freq
        self.n_sub = fr.n_sub
        self.rssi = fr.rssi
        return fr

    @property
    def loss_pct(self) -> float:
        total = self.frames + self.lost
        return 100.0 * self.lost / total if total else 0.0

    def jitter(self) -> tuple[float, float, float]:
        """(mean, sigma, max) of inter-arrival in ms over the current window."""
        if not self.ia_n:
            return 0.0, 0.0, 0.0
        mean = self.ia_sum / self.ia_n
        var = self.ia_sumsq / self.ia_n - mean * mean
        return mean, (var ** 0.5 if var > 0 else 0.0), self.ia_max

    def window_snapshot(self, dt: float) -> dict:
        """Close the current window: return its figures and reset the window accumulators."""
        mean, sd, mx = self.jitter()
        snap = {
            "fps": round(self.win_frames / dt, 1) if dt else 0.0,
            "kbs": round(self.win_bytes / dt / 1024, 1) if dt else 0.0,
            "frames": self.frames, "lost": self.lost, "bad": self.bad,
            "loss_pct": round(self.loss_pct, 2),
            "jitter_ms": round(mean, 2), "jitter_sd": round(sd, 2), "jitter_max": round(mx, 2),
            "rssi": self.rssi, "n_sub": self.n_sub,
            "send_freq": self.send_freq, "seq": self.last_seq,
        }
        self.win_frames = 0
        self.win_bytes = 0
        self.ia_sum = 0.0
        self.ia_sumsq = 0.0
        self.ia_n = 0
        self.ia_max = 0.0
        return snap


@dataclass
class FlowStats:
    """All sources of one capture, keyed by (ip, port) or any hashable label."""

    sources: dict = field(default_factory=dict)

    def ingest(self, src, datagram: bytes, arrival_us: int) -> cp.CsiFrame | None:
        st = self.sources.get(src)
        if st is None:
            st = self.sources[src] = SourceStats()
        return st.ingest(datagram, arrival_us)

    def totals(self) -> dict:
        frames = sum(s.frames for s in self.sources.values())
        lost = sum(s.lost for s in self.sources.values())
        bad = sum(s.bad for s in self.sources.values())
        total = frames + lost
        return {"frames": frames, "lost": lost, "bad": bad,
                "bytes": sum(s.bytes for s in self.sources.values()),
                "loss_pct": (100.0 * lost / total) if total else 0.0}

    def window_snapshot(self, dt: float) -> dict:
        def key(s):
            return f"{s[0]}:{s[1]}" if isinstance(s, tuple) else str(s)
        return {key(s): st.window_snapshot(dt) for s, st in self.sources.items()}
