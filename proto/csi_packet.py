"""csi_packet.py — raw-CSI UDP packet contract (frozen 2026-06-13, rev. 16-byte header).

MUST match the firmware-side `csi_packet.h` byte for byte (see proto/FORMAT.md).
Little-endian binary, 1 datagram = 1 frame: fixed 16-byte header + iq[n_sub*2] int8.

Layout:
  @0 magic u32 'CSI1' | @4 seq u32 | @8 local_timestamp u32 µs
  @12 rssi i8 | @13 n_sub u8 | @14 send_freq u8 | @15 _pad u8 | @16 iq i8[n_sub*2]
"""
import struct
from dataclasses import dataclass

CSI_MAGIC = 0x43534931               # "CSI1"
HDR_FMT = "<IIIbBBB"                 # LE : 3×u32, i8(rssi), u8(n_sub), u8(send_freq), u8(_pad)
HDR_SIZE = struct.calcsize(HDR_FMT)  # == 16
MAX_SUB = 64
PKT_MAX_SIZE = HDR_SIZE + MAX_SUB * 2  # 144

# Transport (not part of the format) — must match CSI_COLLECTOR_PORT on the firmware side.
COLLECTOR_PORT = 5566

assert HDR_SIZE == 16, HDR_SIZE       # the layout gate, in one line


@dataclass
class CsiFrame:
    seq: int
    local_timestamp: int   # µs
    rssi: int
    n_sub: int
    send_freq: int         # current nominal rate (Hz)
    iq: bytes              # n_sub*2 raw int8 bytes (interleaved I,Q)


def pack_frame(f: CsiFrame, pad: int = 0) -> bytes:
    assert len(f.iq) == f.n_sub * 2, "len(iq) must equal n_sub*2"
    return struct.pack(HDR_FMT, CSI_MAGIC, f.seq, f.local_timestamp,
                       f.rssi, f.n_sub, f.send_freq, pad) + f.iq


def parse_frame(datagram: bytes) -> CsiFrame:
    if len(datagram) < HDR_SIZE:
        raise ValueError(f"datagram too short: {len(datagram)} < {HDR_SIZE}")
    magic, seq, ts, rssi, n_sub, send_freq, _pad = struct.unpack(
        HDR_FMT, datagram[:HDR_SIZE])
    if magic != CSI_MAGIC:
        raise ValueError(f"unexpected magic: {magic:#010x}")
    iq = datagram[HDR_SIZE:HDR_SIZE + n_sub * 2]
    if len(iq) != n_sub * 2:
        raise ValueError(f"truncated payload: {len(iq)} != {n_sub * 2} (loss/fragmentation?)")
    return CsiFrame(seq, ts, rssi, n_sub, send_freq, iq)


if __name__ == "__main__":
    # expected offsets (same as the _Static_assert in the C header)
    assert struct.calcsize("<I") == 4            # seq @4
    assert struct.calcsize("<II") == 8           # ts @8
    assert struct.calcsize("<III") == 12         # rssi @12
    assert struct.calcsize("<IIIb") == 13        # n_sub @13
    assert struct.calcsize("<IIIbB") == 14       # send_freq @14
    assert struct.calcsize("<IIIbBB") == 15      # _pad @15
    assert struct.calcsize("<IIIbBBB") == 16     # iq @16
    print(f"HDR_SIZE={HDR_SIZE}  PKT_MAX_SIZE={PKT_MAX_SIZE}  COLLECTOR_PORT={COLLECTOR_PORT}")

    f = CsiFrame(seq=0x01020304, local_timestamp=0x05060708, rssi=-50, n_sub=4,
                 send_freq=50,
                 iq=bytes([1 & 0xFF, (-1) & 0xFF, 2 & 0xFF, (-2) & 0xFF,
                           3 & 0xFF, (-3) & 0xFF, 4 & 0xFF, (-4) & 0xFF]))
    raw = pack_frame(f, pad=0)
    print("golden=" + raw.hex())
    assert parse_frame(raw) == f
    print("roundtrip OK")
