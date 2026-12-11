import math

import pytest

import csi_packet as cp
from flowstats import FlowStats, SourceStats


def dg(seq, n_sub=4, freq=100):
    return cp.pack_frame(cp.CsiFrame(seq=seq & 0xFFFFFFFF, local_timestamp=0, rssi=-60,
                                     n_sub=n_sub, send_freq=freq, iq=bytes(n_sub * 2)))


def feed(st, seqs, period_us=10_000, t0=0):
    for i, s in enumerate(seqs):
        st.ingest(dg(s), t0 + i * period_us)


def test_contiguous_stream_has_no_loss():
    st = SourceStats()
    feed(st, range(100))
    assert (st.frames, st.lost, st.bad) == (100, 0, 0) and st.loss_pct == 0.0


def test_sequence_gaps_are_counted_exactly():
    st = SourceStats()
    seqs = [s for s in range(200) if s not in {10, 50, 51, 52, 199}]
    feed(st, seqs)
    # 10 -> 1, 50..52 -> 3 ; 199 is the tail: nothing after it, so it cannot be seen as lost
    assert st.lost == 4 and st.frames == 195
    assert st.loss_pct == pytest.approx(100 * 4 / 199)


def test_gap_across_u32_wraparound():
    st = SourceStats()
    feed(st, [0xFFFFFFFD, 0xFFFFFFFE, 0x00000001])   # 0xFFFFFFFF and 0 missing
    assert st.lost == 2


def test_duplicates_and_reordering_are_not_loss():
    st = SourceStats()
    feed(st, [0, 1, 2, 2, 1, 3])
    assert st.lost == 0 and st.frames == 6


def test_sender_reboot_is_not_counted_as_loss():
    st = SourceStats()
    feed(st, [5_000_000, 5_000_001, 0, 1, 2])
    assert st.lost == 0 and st.resets == 1


def test_corrupt_datagrams_are_bad_not_parsed_and_leave_a_gap():
    st = SourceStats()
    st.ingest(dg(0), 0)
    assert st.ingest(b"BAD!" + dg(1)[4:], 10_000) is None      # wrong magic
    assert st.ingest(dg(2)[:-3], 20_000) is None                # truncated IQ
    assert st.ingest(b"\x00" * 5, 25_000) is None               # shorter than header
    st.ingest(dg(3), 30_000)
    assert st.bad == 3
    assert st.frames == 2
    assert st.lost == 2            # seq 1 and 2 never arrived intact
    # bad datagrams do not feed the inter-arrival series: one gap of 30 ms only
    assert st.jitter() == (30.0, 0.0, 30.0)


def test_jitter_mean_sigma_max_on_known_arrivals():
    st = SourceStats()
    arrivals = [0, 10_000, 20_000, 40_000, 50_000]   # inter-arrivals 10, 10, 20, 10 ms
    for i, a in enumerate(arrivals):
        st.ingest(dg(i), a)
    mean, sd, mx = st.jitter()
    assert mean == pytest.approx(12.5)
    assert sd == pytest.approx(math.sqrt((3 * 2.5 ** 2 + 7.5 ** 2) / 4))
    assert mx == pytest.approx(20.0)


def test_window_snapshot_resets_window_but_not_cumulative_counters():
    st = SourceStats()
    feed(st, [0, 1, 3])
    snap = st.window_snapshot(dt=1.0)
    assert snap["fps"] == 3.0 and snap["lost"] == 1 and snap["jitter_ms"] == 10.0
    assert snap["kbs"] == pytest.approx(3 * len(dg(0)) / 1024, abs=0.05)
    assert (st.win_frames, st.ia_n, st.ia_max) == (0, 0, 0.0)
    assert st.frames == 3 and st.lost == 1
    st.ingest(dg(4), 100_000)               # 80 ms after the previous arrival
    assert st.window_snapshot(1.0)["jitter_max"] == 80.0


def test_sources_are_accounted_independently():
    fs = FlowStats()
    for i in range(10):
        fs.ingest(("192.0.2.10", 4000), dg(i), i * 10_000)
        if i != 5:
            fs.ingest(("192.0.2.11", 4000), dg(1000 + i), i * 10_000)
    t = fs.totals()
    assert t["frames"] == 19 and t["lost"] == 1 and t["bad"] == 0
    snap = fs.window_snapshot(1.0)
    assert snap["192.0.2.10:4000"]["lost"] == 0 and snap["192.0.2.11:4000"]["lost"] == 1


def test_late_frame_does_not_create_a_fake_gap_afterwards():
    """Regression found while porting: the original collector moved its last-seq marker
    BACK on a reordered frame, so the next in-order frame looked like a loss."""
    st = SourceStats()
    feed(st, [0, 1, 3, 2, 4, 5])      # 2 arrives late
    assert st.lost == 1               # counted once when 3 arrived; never "un-lost" (UDP has no NACK)
    feed(st, [6, 7], t0=100_000)
    assert st.lost == 1
