# csi-ab-lab

[![tests](https://github.com/lolfr/csi-ab-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/lolfr/csi-ab-lab/actions/workflows/tests.yml)

A collector and diagnostic toolkit for a raw Wi-Fi CSI stream (ESP32-S3 → UDP), built to answer one question before any signal processing: *is the acquisition chain itself trustworthy?*

## Why this exists

Small ESP32 boards running Espressif's `esp-csi` were used as room motion sensors in a home lab. The detector worked in one room and drifted in others, and with the on-device pipeline there was no way to tell whether the problem came from the radio, the network, the firmware, or the algorithm. This project moves the analysis off the device: the ESP only streams raw channel state information (64 subcarriers of I/Q) over UDP, and a receiver measures the stream itself before anything is computed on it.

The working rule was the one used on any measurement chain. First characterize the transport: loss, corruption, timing, achievable rate. Then look at the signal, against frozen acceptance criteria.

## What it demonstrates

- **Two failure modes, two counters.** Loss is detected from sequence-number gaps: the ESP numbers every frame it emits. Corruption (bad magic, short header, truncated I/Q payload) is counted separately as `bad`. A network problem and a firmware/format bug point at opposite ends of the chain, so they are never merged into one counter.
- **Timing on the right clock.** Arrival times come from the receiver's monotonic clock, so an NTP step cannot appear as a jitter spike. The ESP's own timestamp travels inside the datagram and is used for resampling. The two clocks are kept separate.
- **Inter-arrival jitter**: mean, σ and max per reporting window (1 s by default; the dashboard plots the last 60 windows), plus whole-session figures and a count of stalls (gaps > 100 ms) offline.
- **Intent vs achievement.** Every frame carries its nominal rate (`send_freq`: 20, 50 or 100 Hz during a rate sweep). The receiver reports the fps it actually achieved. If fps falls short of the nominal rate with zero sequence gaps, the sender emitted fewer frames; the network did not lose them.
- **Receiver self-check.** The UDP receive buffer is read back after being set, because Linux silently caps it at `net.core.rmem_max`. A capped buffer drops frames at the top of a rate sweep, and the loss would wrongly be blamed on the ESP.
- **An additive dashboard.** `--web` adds a live dashboard (stdlib HTTP + Server-Sent Events) without touching the capture path: the capture loop publishes a snapshot under a lock and never reads anything back.
- **A frozen packet contract** (16-byte header, golden bytes pinned by a test), and an offline lab pipeline (load → resample → features → d′/AUC) whose stages each have their own synthetic gate.

## Architecture

```
 ESP32-S3 (firmware/)                            receiver (Raspberry Pi, Python stdlib)
 ┌───────────────────────┐   UDP :5566          ┌──────────────────────────────────────────┐
 │ CSI callback          │  1 datagram = 1 frame│ collector.py                             │
 │  → 16 B header        │ ───────────────────► │   recvfrom → flowstats.SourceStats       │
 │    magic|seq|ts|rssi  │   ≤ 144 bytes        │     ├─ parse ok?  no → bad += 1          │
 │    n_sub|send_freq    │                      │     ├─ seq gap    → lost += gap          │
 │  → 64 × (I,Q) int8    │                      │     └─ Δarrival   → jitter mean/σ/max    │
 └───────────────────────┘                      │   → session.bin (+ arrival_us) + .json   │
                                                │   → --web: snapshot ─► HTTP/SSE dashboard│
                                                └──────────────┬───────────────────────────┘
                                                               │ .bin files
                        ┌──────────────────────────────────────┼─────────────────────────┐
                        ▼                                      ▼                         ▼
              analyze.py (offline replay,          viewer.py (terminal         lab/ load → resample (20 Hz,
              same flowstats code: windows,        sparklines of the most      gap mask) → features (raw/L0/L1)
              stalls, fps vs nominal)              active subcarriers)         → metrics (d′, AUC) → drift
```

Formats (datagram, session file, sidecar) are specified in [`proto/FORMAT.md`](proto/FORMAT.md).

The emitter firmware is in [`firmware/csi_udp_emitter/`](firmware/csi_udp_emitter/) (ESP-IDF 5.4, ESP32-S3): a modified `esp-csi` example that sends each CSI frame as one datagram, numbered on emission. Its C header and the Python decoder are held to the same golden bytes by `tests/test_firmware_contract.py`, which compiles the firmware's own `csi_packet.h` on the host.

## Results (real captures, 100 Hz nominal)

Figures below come from the session sidecars written by the collector and from replaying the recorded `.bin` files through `analyze.py`. The raw captures are not published (see *Status & limitations*); a 5-second excerpt is.

**Transport, 11 captures of 90–173 s (≈ 19 min, 117,500 frames, one ESP32-S3):**

| Metric | Range across captures |
|---|---|
| Sequence-gap loss | 2 frames lost in total (0–0.011 % per capture) |
| Corrupt datagrams | 0 |
| Achieved rate | 100.3–110.2 fps (nominal 100) |
| Inter-arrival mean | 9.1–10.0 ms |
| Inter-arrival σ | 18–32 ms |
| Longest silence | 0.34–1.79 s |
| Stalls > 100 ms | 0.6–1.3 per second |

Almost nothing is lost, but delivery is bursty. Frames arrive in clumps separated by regular freezes of a few hundred milliseconds. Mean and loss alone hide this; σ and max expose it. In practice, an interpolating resampler would invent smooth data across those holes, so `lab/resample.py` masks any grid point that falls in a real gap longer than 100 ms, and windows that are more than 20 % masked are discarded.

**Two long captures that the counters classify differently:**

| Capture | Duration | Loss | Achieved / nominal | Reading |
|---|---|---|---|---|
| ESP co-located with a second CSI sensing node | 58 min | **26.5 %** | 28.9 / 100 fps | real network loss, plus a 615 s silence and 5 sequence-counter restarts (consistent with sender reboots) |
| Long capture, same setup | 30.6 min | **0 %** | 70.7 / 100 fps | no gaps: the ~30 % shortfall happens *before* the network; the sender itself emitted fewer frames |

These two captures are the reason the tool keeps separate counters. Both runs deliver less than the nominal rate, but one is losing frames on the network and the other is a sender-side rate problem.

**Signal (offline lab pipeline, `lab/`):**

- On a single time-matched capture (empty room, then walking, with a guard band around the transition), amplitude-variance features separate the two classes with **AUC = 1.0** (16 empty vs 18 walking non-overlapping windows) for all three feature variants.
- Across **10 empty-room captures taken at different times over several days**, the median empty-room floor of the raw feature ranged from **34.7 to 127.7** (3.7×, coefficient of variation 0.35). Per-packet common-mode normalisation (variant L1) did **not** reduce that dispersion (CV 0.35 as well). The drift is therefore not a simple gain/AGC effect. A threshold learned once does not transfer across sessions; the fix is an adaptive baseline, not a better static feature. (`lab/results_drift.json`, `lab/drift_empty.py`.)

The collector was built for a rate sweep (20 / 50 / 100 Hz); that is why every frame carries its nominal `send_freq` and why the receive buffer is checked. Only 100 Hz sessions are in the archive this export was made from, so no figures are given for 20 and 50 Hz.

## Running it

Python ≥ 3.10. The collector, analyser and viewer use only the standard library; the `lab/` pipeline needs `numpy`.

```sh
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python3 -m pytest -q                      # 32 tests: packet contract, loss/corruption/jitter
                                          # accounting, offline replay, real-UDP loopback, lab gates

# offline diagnostics on the shipped samples
python3 analyze.py samples/synthetic_100hz_faults.bin --window 2
python3 analyze.py samples/real_empty_room_5s.bin
python3 viewer.py  samples/synthetic_100hz_faults.bin

# a synthetic session with known faults (drops, corrupt records, a 300 ms freeze, jitter)
python3 tools/make_synthetic_session.py /tmp/s.bin --frames 1000 --rate 50 \
        --drop 10,11 --corrupt 200 --stall 400:300 --jitter-ms 1

# live capture (needs an ESP streaming the format in proto/FORMAT.md)
python3 collector.py --selftest           # loopback: 4 injected gaps + 3 corrupt datagrams
python3 collector.py --session sweep_50hz --duration 120 --web   # dashboard on http://127.0.0.1:5567/
```

Excerpt of `analyze.py samples/real_empty_room_5s.bin` (real data):

```
[analyze] real_empty_room_5s.bin  638 frames  lost=0  bad=0  loss=0.0%
[analyze] duration=4.996 s  fps=127.49 (nominal [100] Hz)  jitter=7.844±14.446 ms  max=181.534 ms  stalls>100ms=3
```

Over 5 s the achieved rate fluctuates well above nominal; over the full 90 s capture it is 107.8 fps. The three stalls in 5 s match the burst pattern in the table above.

## Status & limitations

- **Extracted from a personal home lab and parked** (September 2026) after the measurements above answered the question it was built for. It is a diagnostic tool, not a product.
- **Firmware.** `firmware/csi_udp_emitter/` is the emitter used for the captures, with the collector address moved from a hard-coded constant to `menuconfig` (placeholder default). It builds with ESP-IDF 5.4.3 for the ESP32-S3; it is not built in CI (no ESP-IDF toolchain there), but its packet header is compiled and checked against the Python decoder on every test run.
- **Data.** The raw captures (≈ 70 MB) are not published. `samples/` holds a synthetic session with known faults (generated by `tools/make_synthetic_session.py`, ground truth in `.truth.json`) and a 5-second real excerpt of an empty room. The CSI format carries no MAC address, SSID or other identifier.
- **Changes made while porting.** The per-source accounting was extracted from the collector into `flowstats.py` so the same code runs live and offline and can be unit-tested. Writing those tests exposed a bug in the original: a reordered (late) datagram moved the sequence marker backwards, so the next in-order frame was counted as a fake loss. The high-water mark is now kept. A corrupt datagram is reported both as `bad` and as a sequence gap; `lost − bad` bounds the pure network loss.
- **Known limits.** Jitter is computed per reporting window, not over a true sliding window. A session file does not record the sender address, so it holds one sender. A late frame that was already counted as lost is not "un-lost" afterwards.
- The `lab/` modules (comments and console output in French) are the analysis notebooks of the experiment. They reference a design document that is not part of this repository.
- The dashboard binds to `127.0.0.1` by default; the UDP socket binds to all interfaces because the ESP must reach it (`--bind` restricts it).

## License

Copyright (C) 2026 Laurent.
Licensed under the GNU Affero General Public License v3.0 or later. See [`LICENSE`](LICENSE).

Exception: `firmware/csi_udp_emitter/` is a modified Espressif example and remains under the Apache License 2.0 ([`firmware/LICENSE-APACHE-2.0`](firmware/LICENSE-APACHE-2.0)).
