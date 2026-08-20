#!/usr/bin/python

import asyncio
from enum import Enum
from typing import Annotated, Any, Dict, List, Tuple, Union

import pynmea2
from commonwealth.mavlink_comm.MavlinkComm import MavlinkMessenger
from commonwealth.settings.manager import PydanticManager
from loguru import logger
from nmea_injector.exceptions import UnsupportedSentenceType, UnsupportedSocketKind
from nmea_injector.MavlinkNMEA import (
    MERGE_ORDER,
    MavlinkGpsInput,
    build_mavlink_gps_input,
    parse_fields_from_sentence,
    parse_mavlink_from_sentence,
)
from nmea_injector.settings import NmeaInjectorSettingsSpecV1, SettingsV1
from pydantic import BaseModel, Field

NMEA_SENTENCE_PREFIXES = ("$", "!")


def split_nmea_sentences(raw_data: str) -> List[str]:
    """Split a raw chunk of NMEA data into individual sentences.

    Receivers commonly emit several sentences per write, delimited by \r\n."""
    return [
        line for line in (chunk.strip() for chunk in raw_data.splitlines()) if line.startswith(NMEA_SENTENCE_PREFIXES)
    ]


def is_complete_sentence(candidate: str) -> bool:
    """Whether a chunk carrying no trailing delimiter is nonetheless a whole sentence.

    Sentences end in a checksum, so validating it tells a sentence written without its
    terminator apart from the first half of one split across two reads."""
    try:
        pynmea2.parse(candidate.strip(), check=True)
    except (pynmea2.ParseError, ValueError):
        return False
    return True


class SocketKind(str, Enum):
    """Available server sockets"""

    UDP = "UDP"
    TCP = "TCP"


class NMEASocket(BaseModel):
    """NMEA server socket.
    Serializable model containing the necessary information (network and mavlink-wise) used to specify a socket."""

    kind: SocketKind
    port: Annotated[int, Field(gt=1023, lt=65536)]
    component_id: Annotated[int, Field(gt=25, lt=250)]

    def __str__(self) -> str:
        return f"{self.kind}:{self.port}"

    def __hash__(self) -> int:
        return hash(str(self))

    @staticmethod
    def from_settings_spec(settings_spec: NmeaInjectorSettingsSpecV1) -> "NMEASocket":
        return NMEASocket(
            kind=settings_spec.kind,
            port=settings_spec.port,
            component_id=settings_spec.component_id,
        )

    def to_settings_spec(self) -> NmeaInjectorSettingsSpecV1:
        return NmeaInjectorSettingsSpecV1(
            kind=self.kind,
            port=self.port,
            component_id=self.component_id,
        )


class NmeaForwarder:
    """NMEA-to-Mavlink handling shared by the TCP and UDP protocols."""

    def __init__(self, component_id: int) -> None:
        super().__init__()
        self.mavlink2rest = MavlinkMessenger()
        self.mavlink2rest.set_component_id(component_id)

    def forward_sentences(self, message: str) -> None:
        for package in TrafficController.parse_mavlink_packages(message):
            asyncio.create_task(TrafficController.forward_message(package, self.mavlink2rest))
            logger.info("Successfully forwarded mavlink coordinates package.")


class TcpNmeaProtocol(NmeaForwarder, asyncio.Protocol):
    """Protocol class used to interface with Python's TCP Transport API."""

    MAX_BUFFER_SIZE = 4096

    def __init__(self, component_id: int) -> None:
        super().__init__(component_id)
        self._buffer = ""

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        """Behavior when a new connection is stablished."""
        logger.debug(f"New TCP connection with {transport.get_extra_info('peername')}.")
        self.transport = transport

    def data_received(self, data: bytes) -> None:
        """What happens when data is received from a client socket."""
        self._buffer += data.decode(errors="replace")
        logger.info(f"Message received for component {self.mavlink2rest.component_id}: {self._buffer!r}")

        # TCP is a stream, so a read can end mid-sentence. Everything up to the last
        # delimiter is complete; whatever follows it may or may not be.
        complete, _, tail = self._buffer.rpartition("\n")
        if tail and is_complete_sentence(tail):
            # A whole sentence written without its terminator must not be held back
            # waiting for a delimiter that may be a second away, or may never come.
            complete = f"{complete}\n{tail}" if complete else tail
            tail = ""
        self._buffer = tail

        if len(self._buffer) > self.MAX_BUFFER_SIZE:
            logger.warning("Discarding TCP buffer: no complete sentence found.")
            self._buffer = ""
        if complete:
            self.forward_sentences(complete)

    def eof_received(self) -> None:
        """Flush whatever the peer left behind when it closes the connection."""
        if self._buffer:
            self.forward_sentences(self._buffer)
            self._buffer = ""


class UdpNmeaProtocol(NmeaForwarder, asyncio.DatagramProtocol):
    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        """Behavior when a new connection is stablished."""
        logger.debug(f"New UDP connection with {transport.get_extra_info('peername')}.")
        self.transport = transport

    def datagram_received(self, data: bytes, addr: Tuple[str, int]) -> None:
        """What happens when data is received from a client socket."""
        message = data.decode(errors="replace")
        logger.info(f"Message received for component {self.mavlink2rest.component_id}: {message!r}")
        # Each datagram is self-contained, so there is no buffering across datagrams: a
        # dropped one would leave a partial sentence glued to the next.
        self.forward_sentences(message)


class TrafficController:
    """Responsible for managing NMEA server sockets and traffic NMEA data between them and the Mavlink channel."""

    def __init__(self) -> None:
        self._socks: Dict[NMEASocket, Union[asyncio.AbstractServer, asyncio.BaseTransport]] = {}
        self._settings_manager = PydanticManager("nmea-injector", SettingsV1)

    async def load_socks_from_settings(self) -> None:
        self._settings_manager.load()
        for nmea_settings_spec in self._settings_manager.settings.specs:
            await self.add_sock(NMEASocket.from_settings_spec(nmea_settings_spec))

    def get_socks(self) -> List[NMEASocket]:
        """Retrieve information about available server sockets."""
        return list(self._socks)

    async def add_sock(self, sock: NMEASocket) -> None:
        """Open a new network server socket and asynchronously wait for connections to arrive."""
        loop = asyncio.get_running_loop()
        server_socket: Union[asyncio.AbstractServer, asyncio.BaseTransport]
        if sock.kind == SocketKind.TCP:
            server_socket = await loop.create_server(lambda: TcpNmeaProtocol(sock.component_id), "0.0.0.0", sock.port)
        elif sock.kind == SocketKind.UDP:
            server_socket, _ = await loop.create_datagram_endpoint(
                lambda: UdpNmeaProtocol(sock.component_id), local_addr=("0.0.0.0", sock.port)
            )
        else:
            raise UnsupportedSocketKind(f"Got {sock.kind}. Expected one of: {[kind.value for kind in SocketKind]}.")
        self._socks[sock] = server_socket
        settings_spec = sock.to_settings_spec()
        if settings_spec not in self._settings_manager.settings.specs:
            self._settings_manager.settings.specs.append(settings_spec)
            self._settings_manager.save()
        logger.debug(f"Added new sock: {sock}.")

    def remove_sock(self, sock: NMEASocket) -> None:
        """Remove existing socket."""
        server_socket = self._socks.pop(sock, None)
        if server_socket is None:
            raise ValueError(f"Socket {sock} does not exist.")
        server_socket.close()
        self._settings_manager.settings.specs.remove(sock.to_settings_spec())
        self._settings_manager.save()
        logger.debug(f"Removed sock. Socks now: {self.get_socks()}.")

    @staticmethod
    def parse_mavlink_package(nmea_msg: str) -> MavlinkGpsInput:
        """Transform a single NMEA sentence into a proper Mavlink GPS_INPUT package."""
        nmea_sentence = pynmea2.parse(nmea_msg)
        return parse_mavlink_from_sentence(nmea_sentence)

    @staticmethod
    def parse_mavlink_packages(raw_data: str) -> List[MavlinkGpsInput]:
        """Transform a chunk possibly holding several NMEA sentences into Mavlink GPS_INPUT packages.

        The sentences of one burst describe a single fix from different angles, so their
        fields are merged into one package rather than sent as competing updates."""
        fields_by_type: Dict[str, Dict[str, Any]] = {}
        for sentence in split_nmea_sentences(raw_data):
            try:
                nmea_sentence = pynmea2.parse(sentence)
                fields_by_type[nmea_sentence.sentence_type] = parse_fields_from_sentence(nmea_sentence)
            except UnsupportedSentenceType:
                # Bursts routinely carry sentences we take nothing from (GSA, GSV, ...).
                logger.debug(f"Ignoring sentence of unsupported type: {sentence}")
            except (pynmea2.ParseError, AttributeError, ValueError) as error:
                # AttributeError: proprietary sentences carry no sentence_type.
                # Either way, one bad sentence must not discard the rest of the burst.
                logger.warning(f"Could not parse NMEA sentence '{sentence}': {error}")

        # Merge poorest source first, so that where two sentences carry the same field the
        # richer one wins, while fields only one of them provides are all preserved.
        merged: Dict[str, Any] = {}
        for sentence_type in MERGE_ORDER:
            merged.update(fields_by_type.get(sentence_type, {}))

        if "lat" not in merged or "lon" not in merged:
            # No sentence in the burst carried a position: nothing to inject.
            logger.debug("No position found in received NMEA data.")
            return []

        return [build_mavlink_gps_input(merged)]

    @staticmethod
    async def forward_message(message: MavlinkGpsInput, mavlink2rest: MavlinkMessenger) -> None:
        """Forward Mavlink message package to Mavlink2Rest, on the specified component ID."""
        await mavlink2rest.send_mavlink_message(message.model_dump())

    def __del__(self) -> None:
        for server_socket in self._socks.values():
            server_socket.close()
