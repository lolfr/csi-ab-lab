import pytest

import csi_packet as cp

GOLDEN = "314953430403020108070605ce043200" "01ff02fe03fd04fc"


def frame(**kw):
    d = dict(seq=0x01020304, local_timestamp=0x05060708, rssi=-50, n_sub=4, send_freq=50,
             iq=bytes([1, 0xFF, 2, 0xFE, 3, 0xFD, 4, 0xFC]))
    d.update(kw)
    return cp.CsiFrame(**d)


def test_header_is_16_bytes_and_golden_bytes_are_stable():
    assert cp.HDR_SIZE == 16 and cp.PKT_MAX_SIZE == 144
    raw = cp.pack_frame(frame())
    assert raw.hex() == GOLDEN          # the firmware must produce exactly these bytes
    assert cp.parse_frame(raw) == frame()


@pytest.mark.parametrize("mutate, msg", [
    (lambda r: r[:10], "too short"),
    (lambda r: b"BAD!" + r[4:], "magic"),
    (lambda r: r[:-1], "truncated"),
])
def test_parse_rejects_malformed(mutate, msg):
    with pytest.raises(ValueError, match=msg):
        cp.parse_frame(mutate(cp.pack_frame(frame())))


def test_trailing_bytes_are_ignored():
    raw = cp.pack_frame(frame()) + b"\x00\x00"
    assert cp.parse_frame(raw) == frame()
