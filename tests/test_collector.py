import socket

import collector


def _free_udp_port():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_loopback_selftest_counts_gaps_and_corrupt_frames():
    """Real UDP socket on loopback: 200 frames, 4 seq gaps, 3 corrupt datagrams."""
    assert collector.selftest(port=_free_udp_port(), quiet=True) == 0


def test_refuses_to_overwrite_an_existing_session(tmp_path, capsys):
    (tmp_path / "s.bin").write_bytes(b"")
    try:
        collector.run("s", str(tmp_path), _free_udp_port(), stop_after=0.1, quiet=True)
    except SystemExit as e:
        assert e.code == 2
    else:
        raise AssertionError("should have refused")
