# Wire and file formats

## 1. UDP datagram (ESP32-S3 → collector)

One datagram = one CSI frame. Little-endian, no padding between fields, fixed
16-byte header followed by the raw IQ payload. Default destination port: **5566**.

| Offset | Type | Field | Meaning |
|---:|---|---|---|
| 0 | `u32` | `magic` | `0x43534931` (`"CSI1"` read as a little-endian u32) |
| 4 | `u32` | `seq` | frame counter, +1 for every frame the ESP **emits**; wraps at 2^32 |
| 8 | `u32` | `local_timestamp` | ESP clock at CSI capture, µs; wraps every ~71.6 min |
| 12 | `i8` | `rssi` | RSSI of the packet that produced the CSI, dBm |
| 13 | `u8` | `n_sub` | number of subcarriers in the payload (≤ 64) |
| 14 | `u8` | `send_freq` | nominal emission rate currently configured, Hz (20, 50, 100…) |
| 15 | `u8` | `_pad` | 0 |
| 16 | `i8[n_sub*2]` | `iq` | interleaved I, Q per subcarrier, signed 8-bit |

Maximum size: 16 + 64 × 2 = **144 bytes** (well below any MTU: no fragmentation).

What the receiver derives from it:

- **loss** — `seq` gaps. Because `seq` increments on emission, a gap means the
  frame left the ESP and never arrived intact.
- **corruption** — a datagram that is shorter than the header, has the wrong
  magic, or carries fewer than `n_sub*2` IQ bytes. Counted as `bad`, separately.
- **rate shortfall at the source** — `send_freq` is the *intent*; if the
  measured fps is below it with **no** sequence gaps, the ESP simply emitted
  fewer frames (the network is not the culprit).

`proto/csi_packet.py` is the Python reference; `tests/test_proto.py` pins a
golden byte string the firmware must reproduce:

```
CsiFrame(seq=0x01020304, local_timestamp=0x05060708, rssi=-50, n_sub=4,
         send_freq=50, iq=[1,-1, 2,-2, 3,-3, 4,-4])
→ 314953430403020108070605ce04320001ff02fe03fd04fc
```

### Firmware side

The emitter is [`firmware/csi_udp_emitter/`](../firmware/csi_udp_emitter/), a modified
Espressif `esp-csi` example for the ESP32-S3. Its `main/csi_packet.h` mirrors this table with
`_Static_assert(offsetof(...))` on every field, so a layout drift fails the firmware build
rather than the measurement. `proto/proto_check.c` compiles that same header on the host, and
`tests/test_firmware_contract.py` requires its output to match `pack_frame()` byte for byte.

## 2. Session file (`.bin`) written by the collector

```
repeated:
  arrival_us  u64 LE   receiver MONOTONIC clock (time.monotonic_ns() // 1000)
  len         u16 LE   datagram length
  datagram    len bytes, exactly as received
```

Two clocks are kept apart on purpose: `arrival_us` measures the network
(jitter, stalls); `local_timestamp` inside the datagram is the physical time
base used to resample the CSI onto a uniform grid (`lab/resample.py`).

The collector writes only datagrams that parse. Readers (`analyze.py`,
`viewer.py`, `lab/load.py`) still skip unparsable records and stop cleanly on a
truncated trailing record, so a file can be read while it is being written.
The file does not record the sender address: one file = one sender.

## 3. Sidecar (`.json`)

Written at the end of a capture: `frames`, `lost`, `bad`, `loss_pct`,
`fps_measured_avg` (frames / wall duration of the capture), `send_freq_nominal`,
`rcvbuf_effective`, `rcvbuf_capped`, `bytes`, `n_sub`, `duration_s`, `started_at`.
