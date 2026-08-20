from datetime import datetime, timezone
from enum import IntEnum, IntFlag
from math import cos, radians, sin
from typing import Any, Callable, Dict, Optional

import pynmea2
from nmea_injector.exceptions import UnsupportedSentenceType
from pydantic import BaseModel

KNOTS_TO_METERS_PER_SECOND = 0.514444

# Sentence types that can contribute to a GPS_INPUT, ordered by how much information each
# one carries.
SUPPORTED_SENTENCE_TYPES = ("GGA", "GNS", "RMC", "GLL")

# Order in which the sentences of one burst are merged. Later entries overwrite earlier
# ones, so where two sentences describe the same field the richer source wins.
MERGE_ORDER = tuple(reversed(SUPPORTED_SENTENCE_TYPES))


class GPS_FIX_TYPE(IntEnum):
    GPS_FIX_TYPE_NO_GPS = 0
    GPS_FIX_TYPE_NO_FIX = 1
    GPS_FIX_TYPE_2D_FIX = 2
    GPS_FIX_TYPE_3D_FIX = 3
    GPS_FIX_TYPE_DGPS = 4
    GPS_FIX_TYPE_RTK_FLOAT = 5
    GPS_FIX_TYPE_RTK_FIXED = 6
    GPS_FIX_TYPE_STATIC = 7
    GPS_FIX_TYPE_PPP = 8


class GPS_INPUT_IGNORE_FLAG(IntFlag):
    GPS_INPUT_IGNORE_FLAG_ALT = 1
    GPS_INPUT_IGNORE_FLAG_HDOP = 2
    GPS_INPUT_IGNORE_FLAG_VDOP = 4
    GPS_INPUT_IGNORE_FLAG_VEL_HORIZ = 8
    GPS_INPUT_IGNORE_FLAG_VEL_VERT = 16
    GPS_INPUT_IGNORE_FLAG_SPEED_ACCURACY = 32
    GPS_INPUT_IGNORE_FLAG_HORIZONTAL_ACCURACY = 64
    GPS_INPUT_IGNORE_FLAG_VERTICAL_ACCURACY = 128


# GGA quality indicator to Mavlink fix type. Values outside this map (6 dead reckoning,
# 7 manual input, 8 simulation) carry no useful fix, so they fall back to NO_FIX.
GGA_QUALITY_TO_FIX_TYPE = {
    0: GPS_FIX_TYPE.GPS_FIX_TYPE_NO_FIX,
    1: GPS_FIX_TYPE.GPS_FIX_TYPE_3D_FIX,
    2: GPS_FIX_TYPE.GPS_FIX_TYPE_DGPS,
    3: GPS_FIX_TYPE.GPS_FIX_TYPE_3D_FIX,
    4: GPS_FIX_TYPE.GPS_FIX_TYPE_RTK_FIXED,
    5: GPS_FIX_TYPE.GPS_FIX_TYPE_RTK_FLOAT,
}

# Fields no supported NMEA sentence provides, so they are ignored unconditionally.
ALWAYS_IGNORED_FLAGS = (
    GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_VDOP
    | GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_VEL_VERT
    | GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_SPEED_ACCURACY
    | GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_HORIZONTAL_ACCURACY
    | GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_VERTICAL_ACCURACY
)

# Flags raised only when the merged data lacks the corresponding field, so that a burst
# without a GGA does not advertise altitude 0 and HDOP 0 as if they were measured.
IGNORE_FLAG_BY_FIELD = {
    "alt": GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_ALT,
    "hdop": GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_HDOP,
    "vn": GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_VEL_HORIZ,
}


class Mavlink2RestBitEnum(BaseModel):
    bits: int


nmea_ignore_flags = (
    GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_SPEED_ACCURACY
    | GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_VEL_VERT
    | GPS_INPUT_IGNORE_FLAG.GPS_INPUT_IGNORE_FLAG_VEL_HORIZ
)


class MavlinkGpsInput(BaseModel):
    """Mavlink's package specification to input GPS data into stream (GPS_INPUT)."""

    type: str = "GPS_INPUT"
    time_usec: Optional[int] = 0
    gps_id: Optional[int] = 0
    ignore_flags: Optional[Mavlink2RestBitEnum] = Mavlink2RestBitEnum(bits=nmea_ignore_flags.value)
    time_week_ms: Optional[int] = 0
    time_week: Optional[int] = 0
    fix_type: Optional[int] = GPS_FIX_TYPE.GPS_FIX_TYPE_3D_FIX.value
    lat: int
    lon: int
    alt: Optional[float] = 0
    hdop: Optional[float] = 0
    vdop: Optional[float] = 0
    vn: Optional[float] = 0
    ve: Optional[float] = 0
    vd: Optional[float] = 0
    speed_accuracy: Optional[float] = 0
    horiz_accuracy: Optional[float] = 0
    vert_accuracy: Optional[float] = 0
    satellites_visible: Optional[int] = 0
    yaw: Optional[int] = 0


def _fix_type_from_gga_quality(raw_quality: Any) -> int:
    """Map a GGA quality indicator onto a Mavlink fix type."""
    return int(GGA_QUALITY_TO_FIX_TYPE.get(int(raw_quality), GPS_FIX_TYPE.GPS_FIX_TYPE_NO_FIX))


def parse_fields_from_sentence(msg: pynmea2.NMEASentence) -> Dict[str, Any]:
    """Extract every GPS_INPUT field a single NMEA sentence can provide.

    Only the fields the sentence actually carries are returned, so that the output of
    several sentences describing one fix can be merged without absent values overwriting
    measured ones."""
    if msg.sentence_type not in SUPPORTED_SENTENCE_TYPES:
        raise UnsupportedSentenceType(
            f"Supported types are {list(SUPPORTED_SENTENCE_TYPES)}. Received {msg.sentence_type}"
        )

    fields: Dict[str, Any] = {}

    def put(key: str, raw: Any, cast: Callable[[Any], Any]) -> None:
        """Record a field only if the sentence carries a usable value for it.

        Receivers leave numeric fields empty while they have no fix, and a single
        unparsable field must not cost us the rest of the sentence."""
        if raw in (None, ""):
            return
        try:
            fields[key] = cast(raw)
        except (TypeError, ValueError):
            return

    # An empty lat/lon means "no fix". pynmea2 converts those to 0.0, which would be
    # injected as a position in the Gulf of Guinea rather than rejected.
    if getattr(msg, "lat", "") and getattr(msg, "lon", ""):
        # Convert NMEA lat/long data from "float degrees" to "int degrees ^7"
        put("lat", msg.latitude, lambda value: int(value * 1e7))
        put("lon", msg.longitude, lambda value: int(value * 1e7))

    if msg.sentence_type == "GGA":
        put("hdop", msg.horizontal_dil, float)
        put("alt", msg.altitude, float)
        put("satellites_visible", msg.num_sats, int)
        put("fix_type", msg.gps_qual, _fix_type_from_gga_quality)
    elif msg.sentence_type == "GNS":
        put("hdop", msg.hdop, float)
        put("satellites_visible", msg.num_sats, int)
    elif msg.sentence_type == "RMC":
        # RMC is the only supported sentence carrying velocity, as speed over ground in
        # knots plus true course. Vertical velocity stays ignored.
        fields.update(_velocity_fields(msg))
        # RMC is also the only one with a date, so it alone can produce an absolute time.
        if msg.datestamp and msg.timestamp:
            put(
                "time_usec",
                datetime.combine(msg.datestamp, msg.timestamp, tzinfo=timezone.utc),
                lambda value: int(value.timestamp() * 1e6),
            )

    return fields


def _velocity_fields(msg: pynmea2.NMEASentence) -> Dict[str, float]:
    """Convert an RMC's speed over ground and true course into north/east velocities."""
    if msg.spd_over_grnd in (None, "") or msg.true_course in (None, ""):
        return {}
    try:
        speed = float(msg.spd_over_grnd) * KNOTS_TO_METERS_PER_SECOND
        course = radians(float(msg.true_course))
    except (TypeError, ValueError):
        return {}
    return {"vn": speed * cos(course), "ve": speed * sin(course)}


def ignore_flags_for_fields(fields: Dict[str, Any]) -> int:
    """Build the GPS_INPUT ignore mask matching the fields actually present."""
    flags = ALWAYS_IGNORED_FLAGS
    for field, flag in IGNORE_FLAG_BY_FIELD.items():
        if field not in fields:
            flags |= flag
    return int(flags)


def build_mavlink_gps_input(fields: Dict[str, Any]) -> MavlinkGpsInput:
    """Assemble a GPS_INPUT package from merged sentence fields."""
    return MavlinkGpsInput(ignore_flags=Mavlink2RestBitEnum(bits=ignore_flags_for_fields(fields)), **fields)


def parse_mavlink_from_sentence(msg: pynmea2.NMEASentence) -> MavlinkGpsInput:
    return build_mavlink_gps_input(parse_fields_from_sentence(msg))
