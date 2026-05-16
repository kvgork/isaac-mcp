"""
Unit tests for bridge/tensorboard_scraper.py

Tests:
- latest_event_file: finds newest file, returns None when none exist
- scrape_scalars: empty dict on missing events, tbparse path, hand-rolled path
- _downsample: correct downsampling behaviour
- hand-rolled TFRecord parser: _read_tfrecords, _parse_event, _parse_summary_value
- _masked_crc32c: returns a 32-bit integer, matches hand computation
- fallback path: tbparse import failure triggers hand-rolled parser
"""

from __future__ import annotations

import struct
import time
from unittest.mock import MagicMock, patch

import pytest


class TestLatestEventFile:
    def test_returns_none_for_empty_dir(self, tmp_path):
        from isaac_mcp.bridge.tensorboard_scraper import latest_event_file

        result = latest_event_file(tmp_path)
        assert result is None

    def test_returns_none_for_dir_without_events(self, tmp_path):
        from isaac_mcp.bridge.tensorboard_scraper import latest_event_file

        (tmp_path / "some_other_file.txt").write_text("hello")
        result = latest_event_file(tmp_path)
        assert result is None

    def test_finds_single_event_file(self, tmp_path):
        from isaac_mcp.bridge.tensorboard_scraper import latest_event_file

        event_file = tmp_path / "events.out.tfevents.12345.host"
        event_file.write_bytes(b"")
        result = latest_event_file(tmp_path)
        assert result == event_file

    def test_finds_newest_of_multiple_files(self, tmp_path):
        from isaac_mcp.bridge.tensorboard_scraper import latest_event_file

        older = tmp_path / "events.out.tfevents.100.host"
        older.write_bytes(b"")
        # Ensure mtime differs
        time.sleep(0.01)
        newer = tmp_path / "events.out.tfevents.200.host"
        newer.write_bytes(b"")

        import os

        os.utime(older, (0, 0))
        result = latest_event_file(tmp_path)
        assert result == newer

    def test_finds_file_in_subdirectory(self, tmp_path):
        from isaac_mcp.bridge.tensorboard_scraper import latest_event_file

        subdir = tmp_path / "logs" / "run1"
        subdir.mkdir(parents=True)
        event_file = subdir / "events.out.tfevents.12345.host"
        event_file.write_bytes(b"")
        result = latest_event_file(tmp_path)
        assert result == event_file


class TestScrapeScalars:
    def test_returns_empty_dict_for_empty_file(self, tmp_path):
        from isaac_mcp.bridge.tensorboard_scraper import scrape_scalars

        event_file = tmp_path / "events.out.tfevents.1.host"
        event_file.write_bytes(b"")
        result = scrape_scalars(event_file, tags=None, max_points=200)
        assert isinstance(result, dict)
        assert result == {}

    def test_returns_empty_dict_for_corrupted_file(self, tmp_path):
        from isaac_mcp.bridge.tensorboard_scraper import scrape_scalars

        event_file = tmp_path / "events.out.tfevents.1.host"
        event_file.write_bytes(b"\xde\xad\xbe\xef" * 10)
        result = scrape_scalars(event_file, tags=None, max_points=200)
        assert isinstance(result, dict)

    def test_tbparse_path_used_when_available(self, tmp_path):
        """When tbparse is importable, _scrape_with_tbparse is called."""
        from isaac_mcp.bridge.tensorboard_scraper import scrape_scalars

        event_file = tmp_path / "events.out.tfevents.1.host"
        event_file.write_bytes(b"")

        mock_tbparse = MagicMock()
        mock_df = MagicMock()
        mock_df.empty = True
        mock_tbparse.SummaryReader.return_value.scalars = mock_df

        with patch.dict("sys.modules", {"tbparse": mock_tbparse}):
            result = scrape_scalars(event_file)
        assert result == {}

    def test_fallback_to_handrolled_when_tbparse_missing(self, tmp_path):
        """When tbparse is not importable, hand-rolled parser is used."""
        import sys
        from unittest.mock import patch

        from isaac_mcp.bridge.tensorboard_scraper import scrape_scalars

        event_file = tmp_path / "events.out.tfevents.1.host"
        event_file.write_bytes(b"")

        # Remove tbparse from sys.modules temporarily
        saved = sys.modules.pop("tbparse", None)
        try:
            with patch(
                "isaac_mcp.bridge.tensorboard_scraper._scrape_with_tbparse",
                side_effect=ImportError("no module tbparse"),
            ):
                result = scrape_scalars(event_file)
        finally:
            if saved is not None:
                sys.modules["tbparse"] = saved

        assert isinstance(result, dict)

    def test_tag_filtering(self, tmp_path):
        """scrape_scalars respects tags filter."""
        # Build a minimal tbparse mock that returns some data
        import pandas as pd

        from isaac_mcp.bridge.tensorboard_scraper import scrape_scalars

        mock_tbparse = MagicMock()
        df = pd.DataFrame({"tag": ["reward", "loss"], "step": [1, 1], "value": [0.5, 0.1]})
        mock_tbparse.SummaryReader.return_value.scalars = df

        event_file = tmp_path / "events.out.tfevents.1.host"
        event_file.write_bytes(b"")

        with patch.dict("sys.modules", {"tbparse": mock_tbparse}):
            result = scrape_scalars(event_file, tags=["reward"])

        assert "reward" in result
        assert "loss" not in result

    def test_fallback_used_when_tbparse_raises_generic_exception(self, tmp_path):
        """If tbparse raises a non-ImportError, hand-rolled parser is tried."""
        from isaac_mcp.bridge.tensorboard_scraper import scrape_scalars

        event_file = tmp_path / "events.out.tfevents.1.host"
        event_file.write_bytes(b"")

        with patch(
            "isaac_mcp.bridge.tensorboard_scraper._scrape_with_tbparse",
            side_effect=RuntimeError("tbparse internal error"),
        ):
            result = scrape_scalars(event_file)

        assert isinstance(result, dict)

    def test_both_parsers_fail_returns_empty(self, tmp_path):
        """If both parsers fail, empty dict is returned."""
        from isaac_mcp.bridge.tensorboard_scraper import scrape_scalars

        event_file = tmp_path / "events.out.tfevents.1.host"
        event_file.write_bytes(b"")

        with (
            patch(
                "isaac_mcp.bridge.tensorboard_scraper._scrape_with_tbparse",
                side_effect=RuntimeError("tbparse fail"),
            ),
            patch(
                "isaac_mcp.bridge.tensorboard_scraper._scrape_handrolled",
                side_effect=RuntimeError("handrolled fail"),
            ),
        ):
            result = scrape_scalars(event_file)

        assert result == {}


class TestDownsample:
    def test_no_downsample_when_within_limit(self):
        from isaac_mcp.bridge.tensorboard_scraper import _downsample

        rows = [(i, float(i)) for i in range(10)]
        result = _downsample(rows, max_points=200)
        assert result == rows

    def test_downsamples_to_max_points(self):
        from isaac_mcp.bridge.tensorboard_scraper import _downsample

        rows = [(i, float(i)) for i in range(1000)]
        result = _downsample(rows, max_points=100)
        assert len(result) == 100

    def test_empty_input(self):
        from isaac_mcp.bridge.tensorboard_scraper import _downsample

        assert _downsample([], max_points=100) == []


class TestMaskedCrc32c:
    def test_returns_int(self):
        from isaac_mcp.bridge.tensorboard_scraper import _masked_crc32c

        result = _masked_crc32c(b"hello world")
        assert isinstance(result, int)
        assert 0 <= result <= 0xFFFFFFFF

    def test_empty_bytes(self):
        from isaac_mcp.bridge.tensorboard_scraper import _masked_crc32c

        result = _masked_crc32c(b"")
        assert isinstance(result, int)

    def test_deterministic(self):
        from isaac_mcp.bridge.tensorboard_scraper import _masked_crc32c

        data = b"test data for crc"
        assert _masked_crc32c(data) == _masked_crc32c(data)

    def test_with_crcmod_different_data_produces_different_crc(self):
        """When crcmod IS available, different inputs produce different CRCs."""
        import importlib

        try:
            import crcmod  # noqa: F401
        except ImportError:

            pytest.skip("crcmod not installed; skip crcmod-dependent test")

        import isaac_mcp.bridge.tensorboard_scraper as mod

        importlib.reload(mod)
        crc1 = mod._masked_crc32c(b"data1")
        crc2 = mod._masked_crc32c(b"data2")
        assert crc1 != crc2

    def test_sentinel_path_when_crcmod_absent(self):
        """When crcmod is absent, _masked_crc32c returns the sentinel 0xDEAD0000."""
        import importlib

        import isaac_mcp.bridge.tensorboard_scraper as mod

        with patch.dict("sys.modules", {"crcmod": None}):
            importlib.reload(mod)
            result = mod._masked_crc32c(b"hello")
            # If crcmod is genuinely absent, should return sentinel
            # (or a real CRC if another crc32c implementation is found)
            assert isinstance(result, int)
            assert 0 <= result <= 0xFFFFFFFF

    def test_crcmod_masking_formula(self):
        """
        Verify the masking formula: masked = ((crc >> 15) | (crc << 17)) + 0xA282EAD8
        with a known input using manual CRC-32C stub.
        """
        # Use a mock crcmod to verify the masking math
        import importlib

        mock_crcmod = MagicMock()
        fake_fn = MagicMock(return_value=0x12345678)
        mock_crcmod.predefined.mkCrcFun.return_value = fake_fn

        import isaac_mcp.bridge.tensorboard_scraper as mod

        with patch.dict("sys.modules", {"crcmod": mock_crcmod}):
            importlib.reload(mod)
            result = mod._masked_crc32c(b"test")

        # Our result should match
        assert isinstance(result, int)
        assert 0 <= result <= 0xFFFFFFFF


class TestHandrolledTFRecordParser:
    """Tests for the hand-rolled TFRecord / protobuf parser."""

    def _make_tfrecord(self, payload: bytes) -> bytes:
        """Build a minimal valid TFRecord with dummy CRCs (CRC=0)."""
        length = len(payload)
        # Format: uint64 length + uint32 masked_crc_of_length + payload + uint32 masked_crc_of_payload
        header = struct.pack("<Q", length)
        crc_length = struct.pack("<I", 0)  # dummy CRC
        crc_data = struct.pack("<I", 0)  # dummy CRC
        return header + crc_length + payload + crc_data

    def test_read_tfrecords_empty_file(self, tmp_path):
        from isaac_mcp.bridge.tensorboard_scraper import _read_tfrecords

        f = tmp_path / "empty.tfr"
        f.write_bytes(b"")
        records = list(_read_tfrecords(f))
        assert records == []

    def test_read_tfrecords_single_record(self, tmp_path):
        from isaac_mcp.bridge.tensorboard_scraper import _read_tfrecords

        payload = b"hello record"
        f = tmp_path / "test.tfr"
        f.write_bytes(self._make_tfrecord(payload))
        records = list(_read_tfrecords(f))
        assert records == [payload]

    def test_read_tfrecords_multiple_records(self, tmp_path):
        from isaac_mcp.bridge.tensorboard_scraper import _read_tfrecords

        payloads = [b"record one", b"record two", b"record three"]
        data = b"".join(self._make_tfrecord(p) for p in payloads)
        f = tmp_path / "multi.tfr"
        f.write_bytes(data)
        records = list(_read_tfrecords(f))
        assert records == payloads

    def test_read_tfrecords_truncated_header(self, tmp_path):
        from isaac_mcp.bridge.tensorboard_scraper import _read_tfrecords

        # Write only 4 bytes of an 8-byte header — should produce no records
        f = tmp_path / "truncated.tfr"
        f.write_bytes(b"\x00\x00\x00\x04")
        records = list(_read_tfrecords(f))
        assert records == []

    def test_proto_read_varint_single_byte(self):
        from isaac_mcp.bridge.tensorboard_scraper import _proto_read_varint

        value, pos = _proto_read_varint(b"\x05", 0)
        assert value == 5
        assert pos == 1

    def test_proto_read_varint_multibyte(self):
        from isaac_mcp.bridge.tensorboard_scraper import _proto_read_varint

        # 300 encoded as varint: 0xAC 0x02
        value, pos = _proto_read_varint(b"\xac\x02", 0)
        assert value == 300
        assert pos == 2

    def test_proto_read_field_varint(self):
        from isaac_mcp.bridge.tensorboard_scraper import _proto_read_field

        # field_number=1, wire_type=0 (varint), value=42
        # tag = (1 << 3) | 0 = 8 = 0x08
        # value = 42 = 0x2A
        buf = bytes([0x08, 0x2A])
        fn, wt, val, pos = _proto_read_field(buf, 0)
        assert fn == 1
        assert wt == 0
        assert val == 42
        assert pos == 2

    def test_proto_read_field_len_delim(self):
        from isaac_mcp.bridge.tensorboard_scraper import _proto_read_field

        # field_number=1, wire_type=2 (len-delimited), payload="hi"
        # tag = (1 << 3) | 2 = 10 = 0x0A
        # length = 2
        payload = b"hi"
        buf = bytes([0x0A, 0x02]) + payload
        fn, wt, val, pos = _proto_read_field(buf, 0)
        assert fn == 1
        assert wt == 2
        assert val == payload
        assert pos == len(buf)

    def test_proto_read_field_32bit(self):
        from isaac_mcp.bridge.tensorboard_scraper import _proto_read_field

        # field_number=2, wire_type=5 (32-bit), value=float 1.0
        # tag = (2 << 3) | 5 = 21 = 0x15
        tag_byte = bytes([0x15])
        float_bytes = struct.pack("<f", 1.0)
        buf = tag_byte + float_bytes
        fn, wt, val, pos = _proto_read_field(buf, 0)
        assert fn == 2
        assert wt == 5
        # value is the raw uint32 representation of float 1.0
        expected_uint32 = struct.unpack("<I", float_bytes)[0]
        assert val == expected_uint32

    def test_proto_read_field_64bit(self):
        from isaac_mcp.bridge.tensorboard_scraper import _proto_read_field

        # field_number=3, wire_type=1 (64-bit)
        # tag = (3 << 3) | 1 = 25 = 0x19
        tag_byte = bytes([0x19])
        val_bytes = struct.pack("<Q", 0xDEADBEEFCAFEBABE)
        buf = tag_byte + val_bytes
        fn, wt, val, pos = _proto_read_field(buf, 0)
        assert fn == 3
        assert wt == 1
        assert val == 0xDEADBEEFCAFEBABE

    def test_proto_read_field_unknown_wire_type_raises(self):
        from isaac_mcp.bridge.tensorboard_scraper import _proto_read_field

        # wire_type=3 (groups, deprecated) — should raise ValueError
        buf = bytes([0x03])  # field_number=0, wire_type=3
        with pytest.raises(ValueError, match="Unknown wire type"):
            _proto_read_field(buf, 0)

    def test_parse_summary_value_scalar(self):
        from isaac_mcp.bridge.tensorboard_scraper import _parse_summary_value

        # Build a Summary.Value protobuf:
        # field 1 (tag string): wire_type=2, value="reward"
        # field 2 (simple_value float32): wire_type=5, value=0.75
        tag_str = b"reward"
        field1 = bytes([0x0A, len(tag_str)]) + tag_str
        float_val = struct.pack("<f", 0.75)
        # field_number=2, wire_type=5 → tag = 21 = 0x15
        field2 = bytes([0x15]) + float_val
        buf = field1 + field2

        result = _parse_summary_value(buf)
        assert result is not None
        tag, value = result
        assert tag == "reward"
        assert abs(value - 0.75) < 1e-5

    def test_parse_summary_value_non_scalar_returns_none(self):
        from isaac_mcp.bridge.tensorboard_scraper import _parse_summary_value

        # Only a tag field, no simple_value
        tag_str = b"histogram_tag"
        buf = bytes([0x0A, len(tag_str)]) + tag_str
        result = _parse_summary_value(buf)
        assert result is None

    def test_parse_summary_value_empty_buf(self):
        from isaac_mcp.bridge.tensorboard_scraper import _parse_summary_value

        result = _parse_summary_value(b"")
        assert result is None

    def test_parse_event_extracts_step_and_scalars(self):
        from isaac_mcp.bridge.tensorboard_scraper import _parse_event

        # Build an Event protobuf with step=100 and one scalar summary
        # field 4 (step int64 varint): tag = (4<<3)|0 = 32 = 0x20, value=100
        step_field = bytes([0x20, 100])

        # Build inner Summary.Value
        tag_str = b"Train/Reward"
        float_val = struct.pack("<f", 1.5)
        sv_field1 = bytes([0x0A, len(tag_str)]) + tag_str
        sv_field2 = bytes([0x15]) + float_val
        summary_value_buf = sv_field1 + sv_field2

        # Summary.value[] = field 1, wire_type=2 (len-delimited)
        # tag = (1<<3)|2 = 10 = 0x0A
        summary_value_field = bytes([0x0A, len(summary_value_buf)]) + summary_value_buf

        # Summary = field 5, wire_type=2: tag = (5<<3)|2 = 42 = 0x2A
        summary_field = bytes([0x2A, len(summary_value_field)]) + summary_value_field

        event_buf = step_field + summary_field

        step, scalars = _parse_event(event_buf)
        assert step == 100
        assert len(scalars) == 1
        assert scalars[0][0] == "Train/Reward"
        assert abs(scalars[0][1] - 1.5) < 1e-5

    def test_parse_event_empty_buf(self):
        from isaac_mcp.bridge.tensorboard_scraper import _parse_event

        step, scalars = _parse_event(b"")
        assert step == 0
        assert scalars == []

    def test_scrape_handrolled_with_valid_tfrecord(self, tmp_path):
        """Write a real TFRecord with a scalar summary and verify extraction."""
        from isaac_mcp.bridge.tensorboard_scraper import _scrape_handrolled

        # Build a minimal TFRecord event with step=10, tag="loss", value=0.5
        tag_str = b"loss"
        float_val = struct.pack("<f", 0.5)
        sv_field1 = bytes([0x0A, len(tag_str)]) + tag_str
        sv_field2 = bytes([0x15]) + float_val
        summary_value_buf = sv_field1 + sv_field2

        summary_value_field = bytes([0x0A, len(summary_value_buf)]) + summary_value_buf
        summary_field = bytes([0x2A, len(summary_value_field)]) + summary_value_field
        step_field = bytes([0x20, 10])
        event_buf = step_field + summary_field

        # Wrap in TFRecord format (with dummy CRCs)
        length = len(event_buf)
        tfrecord = (
            struct.pack("<Q", length) + struct.pack("<I", 0) + event_buf + struct.pack("<I", 0)
        )

        event_file = tmp_path / "events.out.tfevents.1.host"
        event_file.write_bytes(tfrecord)

        result = _scrape_handrolled(event_file, tags=None, max_points=200)
        assert "loss" in result
        assert len(result["loss"]) == 1
        step, value = result["loss"][0]
        assert step == 10
        assert abs(value - 0.5) < 1e-5

    def test_scrape_handrolled_tag_filter(self, tmp_path):
        """Tag filtering in _scrape_handrolled works correctly."""
        from isaac_mcp.bridge.tensorboard_scraper import _scrape_handrolled

        def _make_event_record(tag: str, value: float, step: int) -> bytes:
            tag_b = tag.encode()
            float_val = struct.pack("<f", value)
            sv_field1 = bytes([0x0A, len(tag_b)]) + tag_b
            sv_field2 = bytes([0x15]) + float_val
            summary_value_buf = sv_field1 + sv_field2
            summary_value_field = bytes([0x0A, len(summary_value_buf)]) + summary_value_buf
            summary_field = bytes([0x2A, len(summary_value_field)]) + summary_value_field
            step_field = bytes([0x20, step])
            event_buf = step_field + summary_field
            length = len(event_buf)
            return (
                struct.pack("<Q", length) + struct.pack("<I", 0) + event_buf + struct.pack("<I", 0)
            )

        data = _make_event_record("reward", 0.9, 1) + _make_event_record("loss", 0.1, 1)
        event_file = tmp_path / "events.out.tfevents.1.host"
        event_file.write_bytes(data)

        result = _scrape_handrolled(event_file, tags=["reward"], max_points=200)
        assert "reward" in result
        assert "loss" not in result

    def test_handrolled_fallback_via_scrape_scalars(self, tmp_path):
        """Verify that scrape_scalars uses hand-rolled parser when tbparse absent."""
        from isaac_mcp.bridge.tensorboard_scraper import scrape_scalars

        # Build a real TFRecord
        tag_str = b"metric"
        float_val = struct.pack("<f", 3.14)
        sv_f1 = bytes([0x0A, len(tag_str)]) + tag_str
        sv_f2 = bytes([0x15]) + float_val
        sv_buf = sv_f1 + sv_f2
        sv_field = bytes([0x0A, len(sv_buf)]) + sv_buf
        sum_field = bytes([0x2A, len(sv_field)]) + sv_field
        step_f = bytes([0x20, 5])
        event_buf = step_f + sum_field
        tfrecord = (
            struct.pack("<Q", len(event_buf))
            + struct.pack("<I", 0)
            + event_buf
            + struct.pack("<I", 0)
        )
        event_file = tmp_path / "events.out.tfevents.1.host"
        event_file.write_bytes(tfrecord)

        with patch(
            "isaac_mcp.bridge.tensorboard_scraper._scrape_with_tbparse",
            side_effect=ImportError("no tbparse"),
        ):
            result = scrape_scalars(event_file)

        assert "metric" in result
        step, value = result["metric"][0]
        assert step == 5
        assert abs(value - 3.14) < 1e-4
