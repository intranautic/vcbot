import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "install_rocm", Path(__file__).resolve().parents[1] / "packaging/install_rocm.py",
)
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


class RocmInstallerTests(unittest.TestCase):
    def test_reuses_distro_torch_and_environment_without_downloading_torch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            system = root / "system-python"
            system.touch()
            env = root / "rocm"
            python = env / "bin/python"

            def run(command, **kwargs):
                if command[1:3] == ["-m", "venv"]:
                    self.assertEqual(command, [system, "-m", "venv", "--system-site-packages", env])
                    python.parent.mkdir(parents=True)
                    python.touch()
                    (env / "pyvenv.cfg").touch()
                if command[1:3] == ["-m", "pip"]:
                    self.assertEqual(command, [python, "-m", "pip", "install", "vcbot[rocm]", "torch==2.7.1+rocm"])

            with (
                patch.object(installer, "SYSTEM_PYTHON", system),
                patch.object(installer.sys, "argv", ["install_rocm.py", "--venv", str(env), "--install-torch"]),
                patch.object(installer, "install_target", return_value=["vcbot[rocm]"]),
                patch.object(installer, "probe_torch", side_effect=lambda path: (
                    "2.7.1+rocm" if path in (system, python) else None
                )),
                patch.object(installer.subprocess, "run", side_effect=run) as process,
                patch("builtins.print"),
            ):
                installer.main()
                installer.main()

            commands = [call.args[0] for call in process.call_args_list]
            self.assertEqual(sum(command[1:3] == ["-m", "venv"] for command in commands), 1)
            self.assertEqual(sum(command[1:3] == ["-m", "pip"] for command in commands), 2)

    def test_explicit_python_does_not_fall_back_to_distro_or_download_without_permission(self):
        with (
            patch.object(installer.sys, "argv", ["install_rocm.py", "--python", "explicit-python"]),
            patch.object(installer.shutil, "which", return_value="/explicit-python"),
            patch.object(installer, "install_target", return_value=["vcbot[rocm]"]),
            patch.object(installer, "probe_torch", return_value=None) as probe,
            patch.object(installer.subprocess, "run") as process,
        ):
            with self.assertRaisesRegex(SystemExit, "No compatible ROCm PyTorch found"):
                installer.main()
            probe.assert_called_once_with(Path("/explicit-python"))
            process.assert_not_called()

    def test_probe_surfaces_a_crashing_kernel(self):
        with (
            patch.object(installer.subprocess, "run", return_value=subprocess.CompletedProcess([], -11, "", "")),
            patch("builtins.print") as output,
        ):
            self.assertIsNone(installer.probe_torch("/python"))
        self.assertIn("crashed (signal 11)", output.call_args.args[0])
