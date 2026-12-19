from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from basketball_ai.media_runtime import ffmpeg_executable, probe_metadata


class MediaRuntimeTests(unittest.TestCase):
    def test_packaged_ffmpeg_is_used_without_system_installation(self):
        module = types.SimpleNamespace(get_ffmpeg_exe=lambda: "/packaged/ffmpeg")
        with (
            patch("basketball_ai.media_runtime.shutil.which", return_value=None),
            patch.dict(sys.modules, {"imageio_ffmpeg": module}),
        ):
            self.assertEqual(ffmpeg_executable(), "/packaged/ffmpeg")

    def test_opencv_reads_real_video_when_ffprobe_is_absent(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "clip.avi"
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48)
            )
            for _ in range(10):
                writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
            writer.release()
            with patch("basketball_ai.media_runtime.shutil.which", return_value=None):
                metadata = probe_metadata(path)
            self.assertAlmostEqual(metadata["duration_s"], 1)
            self.assertEqual((metadata["width"], metadata["height"]), (64, 48))
