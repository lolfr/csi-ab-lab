"""The firmware header and the Python decoder must agree byte for byte.

Compiles proto/proto_check.c against the firmware's own csi_packet.h (the file
that is built into the ESP32-S3 image) and compares its output with the Python
encoder. A layout drift on either side fails here, before any capture.
"""
import pathlib
import shutil
import subprocess

import pytest

import csi_packet as cp

ROOT = pathlib.Path(__file__).resolve().parents[1]
FW_MAIN = ROOT / "firmware" / "csi_udp_emitter" / "main"
CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


@pytest.fixture(scope="module")
def c_output(tmp_path_factory):
    if CC is None:
        pytest.skip("no C compiler on this host")
    exe = tmp_path_factory.mktemp("cc") / "proto_check"
    subprocess.run(
        [CC, "-std=c11", "-Wall", "-Werror", "-I", str(FW_MAIN),
         str(ROOT / "proto" / "proto_check.c"), "-o", str(exe)],
        check=True, capture_output=True, text=True,
    )
    out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    return dict(line.split("=", 1) for line in out.split() if "=" in line)


def test_c_header_is_16_bytes(c_output):
    assert c_output["sizeof(csi_pkt_hdr_t)"] == "16"


def test_c_and_python_produce_the_same_bytes(c_output):
    iq = bytes(v & 0xFF for v in (1, -1, 2, -2, 3, -3, 4, -4))
    ref = cp.CsiFrame(seq=0x01020304, local_timestamp=0x05060708, rssi=-50,
                      n_sub=4, send_freq=50, iq=iq)
    assert c_output["golden"] == cp.pack_frame(ref).hex()


def test_firmware_port_matches_collector_default(c_output):
    collector = (ROOT / "collector.py").read_text()
    assert c_output["CSI_COLLECTOR_PORT"] in collector
