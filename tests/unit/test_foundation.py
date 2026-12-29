import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from shift.config import ConfigError, load_config


class ConfigurationTests(unittest.TestCase):
    def test_local_defaults(self):
        config = load_config()
        self.assertEqual(config.data_dir, Path.home() / ".shift")
        self.assertIs(config.offline, True)

    def test_paths_resolve_relative_to_config_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            settings = root / "settings.toml"
            settings.write_text('[local]\ndata_dir = "data"\noffline = false\n', encoding="utf-8")
            config = load_config(settings)
            self.assertEqual(config.data_dir, root / "data")
            self.assertIs(config.offline, False)
            self.assertFalse(config.data_dir.exists())

    def test_invalid_settings_raise_config_error(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Path(directory) / "settings.toml"
            for content in ('[local]\noffline = "false"', '[local]\ndata_dir = ""', "[local"):
                with self.subTest(content=content):
                    settings.write_text(content, encoding="utf-8")
                    with self.assertRaises(ConfigError):
                        load_config(settings)


class DoctorCommandTests(unittest.TestCase):
    def run_doctor(self, *arguments):
        return subprocess.run(
            [sys.executable, "-m", "shift", "doctor", *arguments],
            capture_output=True,
            text=True,
            timeout=20,
        )

    def test_doctor_reports_local_configuration_and_disk_space(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Path(directory) / "settings.toml"
            settings.write_text('[local]\ndata_dir = "work"\n', encoding="utf-8")
            result = self.run_doctor("--config", str(settings), "--json")
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(Path(report["data_dir"]), settings.parent.resolve() / "work")
            self.assertIs(report["offline"], True)
            self.assertTrue(report["python_version"])
            self.assertTrue(report["platform"])
            self.assertIsInstance(report["disk_free_bytes"], int)
            self.assertGreaterEqual(report["disk_free_bytes"], 0)

    def test_doctor_reports_missing_config(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "missing.toml")
            result = self.run_doctor("--config", path, "--json")
            self.assertEqual(result.returncode, 1)
            self.assertTrue(json.loads(result.stdout)["error"])
            result = self.run_doctor("--config", path)
            self.assertEqual(result.returncode, 1)
            self.assertTrue(result.stderr.strip())
