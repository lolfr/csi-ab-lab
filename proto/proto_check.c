/* proto_check.c - byte-for-byte gate of the raw-CSI contract (16-byte header).
 * Compiles the firmware's own csi_packet.h on the host, builds the SAME reference
 * frame as proto/csi_packet.py, and prints sizeof/offsets and the golden hex.
 * tests/test_firmware_contract.py runs it and compares with the Python encoder:
 *   cc -I firmware/csi_udp_emitter/main proto/proto_check.c -o /tmp/proto_check
 * Any little-endian host (x86-64, ARM64) is a valid proxy for the ESP32-S3 layout.
 */
#include <stdio.h>
#include <stddef.h>
#include <string.h>
#include "csi_packet.h"

int main(void) {
    printf("sizeof(csi_pkt_hdr_t)=%zu (expected %d)\n", sizeof(csi_pkt_hdr_t), CSI_HDR_SIZE);
    printf("offsets: seq=%zu ts=%zu rssi=%zu n_sub=%zu send_freq=%zu _pad=%zu\n",
           offsetof(csi_pkt_hdr_t, seq), offsetof(csi_pkt_hdr_t, local_timestamp),
           offsetof(csi_pkt_hdr_t, rssi), offsetof(csi_pkt_hdr_t, n_sub),
           offsetof(csi_pkt_hdr_t, send_freq), offsetof(csi_pkt_hdr_t, _pad));
    printf("CSI_COLLECTOR_PORT=%d  PKT_MAX_SIZE=%d\n", CSI_COLLECTOR_PORT, CSI_PKT_MAX_SIZE);

    csi_pkt_hdr_t h;
    h.magic = CSI_MAGIC;
    h.seq = 0x01020304u;
    h.local_timestamp = 0x05060708u;
    h.rssi = -50;
    h.n_sub = 4;
    h.send_freq = 50;
    h._pad = 0;
    int8_t iq[8] = {1, -1, 2, -2, 3, -3, 4, -4};

    unsigned char buf[CSI_PKT_MAX_SIZE];
    memcpy(buf, &h, CSI_HDR_SIZE);
    memcpy(buf + CSI_HDR_SIZE, iq, sizeof(iq));

    printf("golden=");
    for (int i = 0; i < CSI_HDR_SIZE + (int)sizeof(iq); i++) printf("%02x", buf[i]);
    printf("\n");
    return 0;
}
