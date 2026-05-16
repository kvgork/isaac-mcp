"""
TensorBoard event file scraper.

Reads scalar summaries from TensorBoard event files without requiring
a full TensorFlow installation.

Strategy:
1. Try ``import tbparse`` first (lightweight parser).
2. Fall back to a hand-rolled TFRecord reader using ``struct`` + masked
   CRC-32c to parse protobuf-encoded event files.

The hand-rolled parser only extracts ``summary.value[i].simple_value``
fields — sufficient for RL training metrics (reward, loss, episode_len).
"""

from __future__ import annotations

import logging
import struct
from collections.abc import Generator
from pathlib import Path

_logger = logging.getLogger("isaac_mcp.bridge.tensorboard_scraper")

# -----------------------------------------------------------------------
# Public helpers
# -----------------------------------------------------------------------


def latest_event_file(log_dir: Path) -> Path | None:
    """
    Walk *log_dir* recursively and return the newest
    ``events.out.tfevents.*`` file, or None if none found.
    """
    best: Path | None = None
    best_mtime: float = -1.0

    for candidate in log_dir.rglob("events.out.tfevents.*"):
        try:
            mtime = candidate.stat().st_mtime
        except OSError:
            continue
        if mtime > best_mtime:
            best_mtime = mtime
            best = candidate

    return best


def scrape_scalars(
    event_file: Path,
    tags: list[str] | None = None,
    max_points: int = 200,
) -> dict[str, list[tuple[int, float]]]:
    """
    Read scalar summaries from a TensorBoard event file.

    Returns a dict mapping tag -> list of (step, value) tuples,
    downsampled to at most *max_points* entries per tag.

    Args:
        event_file: Path to the ``events.out.tfevents.*`` file.
        tags: If given, only these tags are returned. None = all tags.
        max_points: Maximum number of data points per tag.

    Returns:
        Dict[tag, List[(step, value)]].  Empty dict on any parse error.
    """
    try:
        return _scrape_with_tbparse(event_file, tags, max_points)
    except ImportError:
        _logger.debug("tbparse not available; using hand-rolled TFRecord parser")
        return _scrape_handrolled(event_file, tags, max_points)
    except Exception as exc:
        _logger.warning("tbparse scrape failed (%s); trying hand-rolled parser", exc)
        try:
            return _scrape_handrolled(event_file, tags, max_points)
        except Exception as exc2:
            _logger.warning("Hand-rolled scrape also failed: %s", exc2)
            return {}


# -----------------------------------------------------------------------
# tbparse path
# -----------------------------------------------------------------------


def _scrape_with_tbparse(
    event_file: Path,
    tags: list[str] | None,
    max_points: int,
) -> dict[str, list[tuple[int, float]]]:
    """Parse using tbparse (raises ImportError if not installed)."""
    import tbparse  # type: ignore[import]  # noqa: F401

    reader = tbparse.SummaryReader(str(event_file))
    df = reader.scalars

    results: dict[str, list[tuple[int, float]]] = {}
    if df is None or df.empty:
        return results

    for tag_val, group in df.groupby("tag"):
        tag_str = str(tag_val)
        if tags and tag_str not in tags:
            continue
        rows: list[tuple[int, float]] = list(
            zip(group["step"].tolist(), group["value"].tolist(), strict=False)
        )
        results[tag_str] = _downsample(rows, max_points)

    return results


# -----------------------------------------------------------------------
# Hand-rolled TFRecord parser
# -----------------------------------------------------------------------
#
# TFRecord format (per TensorFlow source):
#   uint64 length
#   uint32 masked_crc32_of_length
#   byte   data[length]
#   uint32 masked_crc32_of_data
#
# Masking: masked_crc = ((crc >> 15) | (crc << 17)) + 0xa282ead8ul
#
# Each record is a serialised tensorflow.core.util.event_pb2.Event.
# We parse just enough of the protobuf wire format to extract:
#   Event.step            (field 4, type varint)
#   Event.summary         (field 5, type len-delimited)
#   Summary.value[]       (field 1, repeated len-delimited)
#   Value.tag             (field 1, type len-delimited string)
#   Value.simple_value    (field 2, type float32 / fixed32)
#
# Proto wire types: 0=varint, 1=64bit, 2=len_delim, 5=32bit


def _masked_crc32c(data: bytes) -> int:
    """Compute TensorBoard's masked CRC-32C."""

    # Python's binascii.crc32 is CRC-32 (not CRC-32C), but TFRecord uses CRC-32C.
    # For correctness we attempt to use crcmod with CRC-32C polynomial.
    # If crcmod is not available we skip CRC validation (return 0 to match nothing),
    # since the hand-rolled parser is a best-effort fallback.
    try:
        import crcmod  # type: ignore[import]

        crc32c_fn = crcmod.predefined.mkCrcFun("crc-32c")
        crc: int = crc32c_fn(data) & 0xFFFFFFFF
    except ImportError:
        # Return sentinel — caller will skip CRC check
        return 0xDEAD0000

    masked = (((crc >> 15) | (crc << 17)) & 0xFFFFFFFF) + 0xA282EAD8
    return masked & 0xFFFFFFFF


def _read_tfrecords(path: Path) -> Generator[bytes, None, None]:
    """Generator yielding raw record bytes from a TFRecord file."""
    with path.open("rb") as fh:
        while True:
            # Read 8-byte length header
            header = fh.read(8)
            if not header:
                break
            if len(header) < 8:
                break
            (length,) = struct.unpack("<Q", header)

            # Skip 4-byte CRC of length
            fh.read(4)

            # Read record data
            data = fh.read(length)
            if len(data) < length:
                break

            # Skip 4-byte CRC of data
            fh.read(4)

            yield data


def _proto_read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    """Read a protobuf varint from buf at pos. Returns (value, new_pos)."""
    result = 0
    shift = 0
    while pos < len(buf):
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            break
        shift += 7
    return result, pos


def _proto_read_field(buf: bytes, pos: int) -> tuple[int, int, int | bytes, int]:
    """
    Read one protobuf field.

    Returns (field_number, wire_type, value_or_bytes, new_pos).
    Raises IndexError / struct.error on truncated data.
    """
    if pos >= len(buf):
        raise IndexError("end of buffer")
    tag, pos = _proto_read_varint(buf, pos)
    field_number = tag >> 3
    wire_type = tag & 0x07

    if wire_type == 0:  # varint
        value, pos = _proto_read_varint(buf, pos)
        return field_number, wire_type, value, pos
    elif wire_type == 1:  # 64-bit
        value = struct.unpack_from("<Q", buf, pos)[0]
        return field_number, wire_type, value, pos + 8
    elif wire_type == 2:  # length-delimited
        length, pos = _proto_read_varint(buf, pos)
        raw_bytes: bytes = buf[pos : pos + length]
        return field_number, wire_type, raw_bytes, pos + length
    elif wire_type == 5:  # 32-bit
        value = struct.unpack_from("<I", buf, pos)[0]
        return field_number, wire_type, value, pos + 4
    else:
        raise ValueError(f"Unknown wire type {wire_type}")


def _parse_summary_value(buf: bytes) -> tuple[str, float] | None:
    """
    Parse a Summary.Value protobuf message.

    Returns (tag, simple_value) or None if not a scalar.
    """
    tag_str = ""
    simple_value: float | None = None
    pos = 0
    try:
        while pos < len(buf):
            field_number, wire_type, value, pos = _proto_read_field(buf, pos)
            if field_number == 1 and wire_type == 2:
                # tag (string)
                tag_str = bytes(value).decode("utf-8", errors="replace")  # type: ignore[arg-type]
            elif field_number == 2 and wire_type == 5:
                # simple_value (float32)
                (simple_value,) = struct.unpack_from("<f", struct.pack("<I", value))  # type: ignore[arg-type]
    except (IndexError, struct.error, ValueError):
        pass

    if simple_value is not None and tag_str:
        return tag_str, simple_value
    return None


def _parse_event(buf: bytes) -> tuple[int, list[tuple[str, float]]]:
    """
    Parse a tensorflow.core.util.event_pb2.Event protobuf message.

    Returns (step, [(tag, simple_value), ...]).
    """
    step = 0
    scalars: list[tuple[str, float]] = []
    pos = 0
    try:
        while pos < len(buf):
            field_number, wire_type, value, pos = _proto_read_field(buf, pos)
            if field_number == 4 and wire_type == 0:
                # step (int64 varint)
                step = int(value)  # type: ignore[call-overload]
            elif field_number == 5 and wire_type == 2:
                # summary (Summary message)
                summary_buf = bytes(value)  # type: ignore[arg-type]
                spos = 0
                while spos < len(summary_buf):
                    fn2, wt2, v2, spos = _proto_read_field(summary_buf, spos)
                    if fn2 == 1 and wt2 == 2:
                        result = _parse_summary_value(bytes(v2))  # type: ignore[arg-type]
                        if result is not None:
                            scalars.append(result)
    except (IndexError, struct.error, ValueError):
        pass

    return step, scalars


def _downsample(rows: list[tuple[int, float]], max_points: int) -> list[tuple[int, float]]:
    """Evenly downsample rows to at most max_points entries."""
    if len(rows) <= max_points:
        return rows
    step = len(rows) / max_points
    return [rows[int(i * step)] for i in range(max_points)]


def _scrape_handrolled(
    event_file: Path,
    tags: list[str] | None,
    max_points: int,
) -> dict[str, list[tuple[int, float]]]:
    """Parse TFRecord event file without tbparse."""
    raw: dict[str, list[tuple[int, float]]] = {}

    for record_bytes in _read_tfrecords(event_file):
        step, scalars = _parse_event(record_bytes)
        for tag_str, value in scalars:
            if tags and tag_str not in tags:
                continue
            raw.setdefault(tag_str, []).append((step, value))

    return {tag: _downsample(pts, max_points) for tag, pts in raw.items()}
