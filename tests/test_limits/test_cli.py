"""Tests for the CLI entry point (card A06).

Uses subprocess to exercise the real CLI against the live system, plus
in-process checks of the argument parser. No stress test is started.
"""
import json
import subprocess
import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]


class TestCliParser(unittest.TestCase):
    def test_snapshot_subcommand(self):
        from limits.cli import _build_parser
        parser = _build_parser()
        args = parser.parse_args(["snapshot"])
        self.assertEqual(args.command, "snapshot")
        self.assertEqual(args.indent, 2)

    def test_check_subcommand(self):
        from limits.cli import _build_parser
        parser = _build_parser()
        args = parser.parse_args(["check", "--peak", "1024", "--headroom", "512"])
        self.assertEqual(args.command, "check")
        self.assertEqual(args.peak, 1024)
        self.assertEqual(args.headroom, 512)
        self.assertEqual(args.label, "")

    def test_check_with_label(self):
        from limits.cli import _build_parser
        parser = _build_parser()
        args = parser.parse_args(
            ["check", "--peak", "1024", "--headroom", "512", "--label", "test"]
        )
        self.assertEqual(args.label, "test")

    def test_check_missing_required_args(self):
        from limits.cli import _build_parser
        parser = _build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["check"])

    def test_unknown_command(self):
        from limits.cli import _build_parser
        parser = _build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["bogus"])


class TestCliSnapshot(unittest.TestCase):
    def test_snapshot_outputs_valid_json(self):
        result = subprocess.run(
            [sys.executable, "-m", "limits", "snapshot"],
            capture_output=True,
            text=True,
            cwd=str(_REPO_ROOT),
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        data = json.loads(result.stdout)
        self.assertIn("memory", data)
        self.assertIn("swap", data)
        self.assertIn("disk", data)
        self.assertIn("self_process", data)
        self.assertGreater(data["memory"]["total_bytes"], 0)
        self.assertGreater(data["memory"]["page_size"], 0)

    def test_snapshot_shows_unavailable_fields(self):
        result = subprocess.run(
            [sys.executable, "-m", "limits", "snapshot"],
            capture_output=True,
            text=True,
            cwd=str(_REPO_ROOT),
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        data = json.loads(result.stdout)
        # Since the A06-safe fix, RSS is measured via rusage_info_v4
        # ri_resident_size (in bytes) instead of being reported unavailable.
        rss = data["self_process"]["rss_bytes"]
        self.assertIsNotNone(rss)
        self.assertGreater(rss, 0)


class TestCliCheck(unittest.TestCase):
    def test_check_with_valid_input(self):
        # Use a very small peak that should be admitted
        result = subprocess.run(
            [sys.executable, "-m", "limits", "check", "--peak", "1024", "--headroom", "0"],
            capture_output=True,
            text=True,
            cwd=str(_REPO_ROOT),
        )
        # Exit code 0 = admit, 1 = refuse, 2 = reject
        self.assertIn(result.returncode, (0, 1), msg=result.stderr)
        data = json.loads(result.stdout)
        self.assertIn(data["verdict"], ("admit", "refuse"))
        self.assertIn("reason", data)
        self.assertEqual(data["projected_peak_bytes"], 1024)
        self.assertEqual(data["rollback_headroom_bytes"], 0)

    def test_check_with_zero_peak_rejected(self):
        result = subprocess.run(
            [sys.executable, "-m", "limits", "check", "--peak", "0", "--headroom", "0"],
            capture_output=True,
            text=True,
            cwd=str(_REPO_ROOT),
        )
        self.assertEqual(result.returncode, 2)
        data = json.loads(result.stdout)
        self.assertEqual(data["verdict"], "reject")

    def test_check_with_negative_peak_rejected(self):
        result = subprocess.run(
            [sys.executable, "-m", "limits", "check", "--peak", "-100", "--headroom", "0"],
            capture_output=True,
            text=True,
            cwd=str(_REPO_ROOT),
        )
        self.assertEqual(result.returncode, 2)
        data = json.loads(result.stdout)
        self.assertEqual(data["verdict"], "reject")

    def test_check_with_huge_peak_refused(self):
        # A peak larger than total RAM should be refused
        result = subprocess.run(
            [sys.executable, "-m", "limits", "check", "--peak", "999999999999999", "--headroom", "0"],
            capture_output=True,
            text=True,
            cwd=str(_REPO_ROOT),
        )
        self.assertEqual(result.returncode, 1)
        data = json.loads(result.stdout)
        self.assertEqual(data["verdict"], "refuse")


if __name__ == "__main__":
    unittest.main()
