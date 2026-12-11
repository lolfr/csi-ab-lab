/* csi_packet.h - raw-CSI UDP wire contract (frozen 2026-06-13, 16-byte header)
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Little-endian (the ESP32-S3 is LE). One datagram = one CSI frame.
 * FIXED 16-byte header (fields ordered widest to narrowest, explicit _pad, so the
 * compiler inserts no hidden padding), followed by n_sub*2 raw int8 I/Q bytes
 * (info->buf as delivered by the driver, no gain compensation on the device).
 *
 * MUST match proto/csi_packet.py BYTE FOR BYTE (checked by tests/test_firmware_contract.py).
 * Maximum datagram size = 16 + 64*2 = 144 bytes (< MTU, never fragmented).
 *
 * Layout:
 *   @0  magic            u32  = CSI_MAGIC ("CSI1") - format/version guard
 *   @4  seq              u32  - frame counter; gaps = lost frames
 *   @8  local_timestamp  u32  - microseconds (rx_ctrl.timestamp); ~71 min wrap handled by the receiver
 *   @12 rssi             i8   - dBm
 *   @13 n_sub            u8   - info->len/2 (64 here); never hard-coded on the receiver
 *   @14 send_freq        u8   - nominal rate in Hz, i.e. the experiment variable, stamped in every frame
 *   @15 _pad             u8   - explicit padding -> header is exactly 16 bytes
 *   @16 iq[n_sub*2]      i8   - interleaved I,Q, raw
 */
#ifndef CSI_PACKET_H
#define CSI_PACKET_H

#include <stdint.h>
#include <stddef.h>

#define CSI_MAGIC  0x43534931u   /* "CSI1"; bump the last digit to break compatibility cleanly */
#define CSI_MAX_SUB  64          /* HT20 max; actual n_sub = info->len/2, sent in the header */

typedef struct __attribute__((packed)) {
    uint32_t magic;              /* @0  CSI_MAGIC */
    uint32_t seq;                /* @4  */
    uint32_t local_timestamp;    /* @8  µs */
    int8_t   rssi;               /* @12 */
    uint8_t  n_sub;              /* @13 */
    uint8_t  send_freq;          /* @14 Hz nominal */
    uint8_t  _pad;               /* @15 -> 16 o pile */
    /* @16 : int8_t iq[n_sub*2] suit dans le datagramme */
} csi_pkt_hdr_t;

#define CSI_HDR_SIZE      16
#define CSI_PKT_MAX_SIZE  (CSI_HDR_SIZE + CSI_MAX_SUB * 2)   /* 144 */

/* Transport (not part of the frame format): direct UDP, ESP -> collector. */
#define CSI_COLLECTOR_PORT  5566

/* Compile-time gate: no padding or offset surprises. */
_Static_assert(sizeof(csi_pkt_hdr_t) == CSI_HDR_SIZE,         "csi_pkt_hdr_t must be 16 bytes (packed)");
_Static_assert(offsetof(csi_pkt_hdr_t, seq) == 4,             "seq @4");
_Static_assert(offsetof(csi_pkt_hdr_t, local_timestamp) == 8, "local_timestamp @8");
_Static_assert(offsetof(csi_pkt_hdr_t, rssi) == 12,           "rssi @12");
_Static_assert(offsetof(csi_pkt_hdr_t, n_sub) == 13,          "n_sub @13");
_Static_assert(offsetof(csi_pkt_hdr_t, send_freq) == 14,      "send_freq @14");
_Static_assert(offsetof(csi_pkt_hdr_t, _pad) == 15,           "_pad @15");

#endif /* CSI_PACKET_H */
