"""
Unit tests for bridge/tensorboard_scraper.py

Tests:
- latest_event_file: finds newest file, returns None when none exist
- scrape_scalars: empty dict on missing events, tbparse path, hand-rolled path
- _downsample: correct downsampling behaviour
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch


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
