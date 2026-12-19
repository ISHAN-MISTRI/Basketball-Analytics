import importlib.util
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    "setup_full_analysis",
    Path(__file__).resolve().parents[1] / "tools/setup_full_analysis.py",
)
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


class FullSetupTests(unittest.TestCase):
    def test_auto_uses_cpu_without_nvidia_tools(self):
        with (
            patch.object(setup.sys, "platform", "win32"),
            patch.object(setup.platform, "machine", return_value="AMD64"),
            patch.object(setup.shutil, "which", return_value=None),
        ):
            self.assertEqual(setup.select_device("auto"), "cpu")

    def test_auto_selects_tested_architecture_and_rejects_newer_gpu_stack(self):
        with (
            patch.object(setup.sys, "platform", "win32"),
            patch.object(setup.platform, "machine", return_value="AMD64"),
            patch.object(setup.shutil, "which", return_value="nvidia-smi"),
            patch.object(setup.subprocess, "run") as run,
        ):
            run.return_value = subprocess.CompletedProcess([], 0, "7.5\n", "")
            self.assertEqual(setup.select_device("auto"), "cuda")
            run.return_value = subprocess.CompletedProcess([], 0, "12.0\n", "")
            self.assertEqual(setup.select_device("auto"), "cpu")

    def test_torch_pair_and_index_match_requested_device(self):
        with patch.object(setup.sys, "platform", "win32"):
            for device, suffix in [("cpu", "cpu"), ("cuda", "cu126")]:
                command = setup.torch_command("python", device)
                self.assertIn("torch==2.6.0", command)
                self.assertIn("torchvision==0.21.0", command)
                self.assertEqual(
                    command[-1], "https://download.pytorch.org/whl/" + suffix
                )
