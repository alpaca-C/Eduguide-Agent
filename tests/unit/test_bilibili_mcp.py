"""Pure parsing helpers of the Bilibili MCP client (no network, no npx)."""

from __future__ import annotations

import pytest

from src.video.bilibili_mcp import BilibiliError, parse_target, parse_transcript


class TestParseTarget:
    def test_full_url(self):
        assert parse_target("https://www.bilibili.com/video/BV1d7wAzsE8V/") == ("BV1d7wAzsE8V", None)

    def test_url_with_part(self):
        url = "https://www.bilibili.com/video/BV1d7wAzsE8V/?p=12&spm_id_from=333"
        assert parse_target(url) == ("BV1d7wAzsE8V", 12)

    def test_bare_bvid(self):
        assert parse_target("BV1rDxK6XEdP") == ("BV1rDxK6XEdP", None)

    def test_share_text_with_extra_words(self):
        assert parse_target("【线性代数】 https://b23.tv/abc  BV1eY4y1W7Gd") == ("BV1eY4y1W7Gd", None)

    @pytest.mark.parametrize("value", ["", "https://example.com/video/123", "av12345"])
    def test_rejects_non_bv(self, value):
        with pytest.raises(BilibiliError):
            parse_target(value)


class TestParseTranscript:
    def test_hours_and_text(self):
        text = "[00:00:00 --> 00:00:01] 第一句\n[01:02:03 --> 01:02:05] 第二句"
        assert parse_transcript(text) == [
            {"start": 0.0, "end": 1.0, "text": "第一句"},
            {"start": 3723.0, "end": 3725.0, "text": "第二句"},
        ]

    def test_minutes_only(self):
        assert parse_transcript("[01:23 --> 01:26] hi") == [
            {"start": 83.0, "end": 86.0, "text": "hi"}
        ]

    def test_skips_blank_and_malformed_lines(self):
        text = "\n[00:00:05 --> 00:00:06]   \n不是字幕\n[00:00:07 --> 00:00:08] 保留"
        assert parse_transcript(text) == [
            {"start": 7.0, "end": 8.0, "text": "保留"}
        ]

    def test_empty(self):
        assert parse_transcript("") == []
