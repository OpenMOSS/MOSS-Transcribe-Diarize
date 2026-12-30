from __future__ import annotations

import unittest
from unittest.mock import patch

from moss_transcribe_diarize.app.ffmpeg import burn_ass_subtitles, detect_ffmpeg, probe_video_info, probe_video_size


class FFmpegTest(unittest.TestCase):
    def test_detect_ffmpeg_reports_missing_tools(self):
        with patch("shutil.which", return_value=None):
            availability = detect_ffmpeg()

        self.assertFalse(availability.available)
        self.assertEqual(availability.to_dict()["available"], False)

    @patch("moss_transcribe_diarize.app.ffmpeg.detect_ffmpeg")
    @patch("moss_transcribe_diarize.app.ffmpeg.probe_media")
    def test_burn_requires_video_not_cover_art(self, probe, tools):
        tools.return_value.available = True
        audio = {"codec_type": "audio"}
        cover = {"codec_type": "video", "disposition": {"attached_pic": 1}}
        for streams in ([audio], [audio, cover]):
            probe.return_value = {"streams": streams}
            with self.assertRaisesRegex(ValueError, "video stream"), patch("subprocess.run") as run:
                burn_ass_subtitles("audio.mp3", "subtitle.ass", "output.mp4")
            run.assert_not_called()
            self.assertEqual(probe_video_info("audio.mp3"), ((1920, 1080), False))

        video = {"codec_type": "video", "width": 640, "height": 360}
        probe.return_value = {"streams": [cover, video]}
        self.assertEqual(probe_video_info("movie.mp4"), ((640, 360), True))

    def test_probe_video_size_returns_default_without_ffprobe(self):
        with patch("moss_transcribe_diarize.app.ffmpeg.detect_ffmpeg") as mocked:
            mocked.return_value.ffprobe = None
            self.assertEqual(probe_video_size("missing.mp4"), (1920, 1080))
            self.assertIsNone(probe_video_info("missing.mp4")[1])


if __name__ == "__main__":
    unittest.main()
