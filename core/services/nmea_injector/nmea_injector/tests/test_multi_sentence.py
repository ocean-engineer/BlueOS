import asyncio
from typing import Any, Dict, List

import pytest
from nmea_injector.MavlinkNMEA import (
    GPS_FIX_TYPE,
    GPS_INPUT_IGNORE_FLAG,
    MavlinkGpsInput,
)
from nmea_injector.TrafficController import (
    TcpNmeaProtocol,
    TrafficController,
    is_complete_sentence,
    split_nmea_sentences,
)

KNOT = 0.514444


def nmea(body: str) -> str:
    """Build a sentence with a valid checksum."""
    checksum = 0
    for char in body:
        checksum ^= ord(char)
    return f"${body}*{checksum:02X}"


def ignore_flags_of(package: MavlinkGpsInput) -> int:
    """Read a package's ignore mask, narrowing the model's optional field."""
    assert package.ignore_flags is not None
    return package.ignore_flags.bits


GGA = nmea("GPGGA,190415.00,4143.86094,N,07035.19365,W,2,11,1.40,15.63,M,,,,")
RMC = nmea("GPRMC,190415.00,A,4143.86094,N,07035.19365,W,5.00,90.00,070826,,")
GNS = nmea("GNGNS,190415.00,4143.86094,N,07035.19365,W,AA,07,9.99,15.6,,,")
VTG = nmea("GPVTG,90.00,T,77.00,M,5.00,N,9.26,K,D")
GSA = nmea("GPGSA,A,3,04,05,,09,12,,,24,,,,,2.5,1.3,2.1")
GGA_NO_FIX = nmea("GPGGA,190415.00,,,,,0,00,,,M,,,,")

BURST = f"{GGA}\r\n{RMC}\r\n"


def test_split_separates_crlf_delimited_sentences() -> None:
    assert split_nmea_sentences(BURST) == [GGA, RMC]


def test_split_accepts_lf_only_and_drops_noise() -> None:
    assert split_nmea_sentences(f"garbage\n{GGA}\n") == [GGA]


def test_split_of_empty_payload_is_empty() -> None:
    assert not split_nmea_sentences("")


def test_burst_produces_a_single_merged_package() -> None:
    packages = TrafficController.parse_mavlink_packages(BURST)
    assert len(packages) == 1


def test_merge_keeps_fields_from_every_sentence() -> None:
    package = TrafficController.parse_mavlink_packages(BURST)[0]
    # Position and the GGA-only fields.
    assert package.lat == pytest.approx(417310156, abs=200)
    assert package.lon < 0
    assert package.alt == pytest.approx(15.63)
    assert package.hdop == pytest.approx(1.40)
    assert package.satellites_visible == 11
    assert package.fix_type == GPS_FIX_TYPE.GPS_FIX_TYPE_DGPS
    # Velocity exists only in the RMC: 5 knots on a 090 true course is due east.
    assert package.vn == pytest.approx(0.0, abs=1e-6)
    assert package.ve == pytest.approx(5 * KNOT, abs=1e-4)
    assert package.time_usec is not None and package.time_usec > 0


def test_richer_sentence_wins_a_shared_field_regardless_of_order() -> None:
    for payload in (f"{GNS}\r\n{GGA}\r\n", f"{GGA}\r\n{GNS}\r\n"):
        package = TrafficController.parse_mavlink_packages(payload)[0]
        assert package.hdop == pytest.approx(1.40)
        assert package.satellites_visible == 11


def test_present_fields_are_not_ignored() -> None:
    flags = ignore_flags_of(TrafficController.parse_mavlink_packages(BURST)[0])
    assert not flags & GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_ALT
    assert not flags & GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_HDOP
    assert not flags & GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_VEL_HORIZ


def test_absent_fields_are_ignored_rather_than_sent_as_zero() -> None:
    flags = ignore_flags_of(TrafficController.parse_mavlink_packages(f"{RMC}\r\n")[0])
    # An RMC carries no altitude, HDOP or satellite count.
    assert flags & GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_ALT
    assert flags & GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_HDOP
    # It does carry velocity.
    assert not flags & GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_VEL_HORIZ


def test_fields_no_sentence_provides_are_always_ignored() -> None:
    flags = ignore_flags_of(TrafficController.parse_mavlink_packages(BURST)[0])
    assert flags & GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_VDOP
    assert flags & GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_VEL_VERT


def test_single_sentence_still_works() -> None:
    package = TrafficController.parse_mavlink_packages(f"{GGA}\r\n")[0]
    assert package.alt == pytest.approx(15.63)


def test_unsupported_sentences_do_not_prevent_the_merge() -> None:
    package = TrafficController.parse_mavlink_packages(f"{GGA}\r\n{VTG}\r\n{GSA}\r\n{RMC}\r\n")[0]
    assert package.satellites_visible == 11
    assert package.ve == pytest.approx(5 * KNOT, abs=1e-4)


def test_corrupt_sentence_does_not_discard_the_rest_of_the_burst() -> None:
    packages = TrafficController.parse_mavlink_packages(f"$GPGGA,BAD,DATA*00\r\n{RMC}\r\n")
    assert len(packages) == 1
    assert packages[0].lat != 0


def test_receiver_without_a_fix_injects_nothing() -> None:
    # An empty lat/lon must not be injected as the 0,0 position.
    assert not TrafficController.parse_mavlink_packages(f"{GGA_NO_FIX}\r\n")


def test_payload_without_any_position_injects_nothing() -> None:
    assert not TrafficController.parse_mavlink_packages(f"{VTG}\r\n")
    assert not TrafficController.parse_mavlink_packages("")


def _feed_tcp(chunks: List[str], monkeypatch: pytest.MonkeyPatch) -> List[Dict[str, Any]]:
    """Push chunks through the TCP protocol, capturing what would be forwarded."""
    sent: List[Dict[str, Any]] = []

    async def capture(message: Any, _mavlink2rest: Any) -> None:
        sent.append(message.model_dump())

    monkeypatch.setattr(TrafficController, "forward_message", staticmethod(capture))

    async def run() -> None:
        protocol = TcpNmeaProtocol(220)
        for chunk in chunks:
            protocol.data_received(chunk.encode())
        await asyncio.sleep(0)  # let the forwarding tasks run

    asyncio.run(run())
    return sent


def test_tcp_burst_in_one_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    assert len(_feed_tcp([BURST], monkeypatch)) == 1


def test_tcp_chunk_ending_mid_sentence_is_reassembled(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = _feed_tcp([BURST[:30], BURST[30:]], monkeypatch)
    assert len(sent) == 1
    assert sent[0]["alt"] == pytest.approx(15.63)


def test_tcp_sentence_by_sentence_stays_honest(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sentences arriving separately cannot be grouped, so each is sent on its own.

    The guarantee is that a partial message never claims data it does not have."""
    sent = _feed_tcp(list(BURST), monkeypatch)
    assert len(sent) == 2
    assert sent[0]["alt"] == pytest.approx(15.63)
    rmc_flags = sent[1]["ignore_flags"]["bits"]
    assert rmc_flags & GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_ALT
    assert rmc_flags & GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_HDOP
    assert sent[1]["lat"] != 0


def test_tcp_buffer_does_not_grow_without_a_delimiter(monkeypatch: pytest.MonkeyPatch) -> None:
    oversized = "$" + "x" * (TcpNmeaProtocol.MAX_BUFFER_SIZE + 10)
    assert not _feed_tcp([oversized], monkeypatch)


def test_tcp_sentence_without_a_terminator_is_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sender that omits the trailing CRLF must not be held back indefinitely."""
    sent = _feed_tcp([GGA], monkeypatch)
    assert len(sent) == 1
    assert sent[0]["alt"] == pytest.approx(15.63)


def test_tcp_truncated_sentence_is_held_not_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    """A half sentence has an invalid checksum, so it waits for its remainder."""
    assert not _feed_tcp([GGA[:30]], monkeypatch)


def test_tcp_incomplete_checksum_is_not_mistaken_for_a_whole_sentence() -> None:
    assert is_complete_sentence(GGA)
    assert not is_complete_sentence(GGA[:30])


def test_tcp_eof_flushes_a_pending_sentence(monkeypatch: pytest.MonkeyPatch) -> None:
    """A peer that writes a sentence and closes must still have it delivered."""
    sent: List[Dict[str, Any]] = []

    async def capture(message: Any, _mavlink2rest: Any) -> None:
        sent.append(message.model_dump())

    monkeypatch.setattr(TrafficController, "forward_message", staticmethod(capture))

    async def run() -> None:
        protocol = TcpNmeaProtocol(220)
        # Deliver a fragment that cannot be validated on its own, then close.
        protocol.data_received(f"{GGA}\r\n$GPRMC,truncated".encode())
        protocol.eof_received()
        await asyncio.sleep(0)

    asyncio.run(run())
    # The GGA went out on arrival; the fragment was flushed at EOF and simply parsed to
    # nothing, which must not raise.
    assert len(sent) == 1
