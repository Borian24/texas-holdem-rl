"""Brak pomiaru, zmierzone zero i zerowy licznik przechodzą przez JSON i CSV."""

import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from evaluation.report_schema import evaluation_row
from evaluation.report_store import CSV_NAME, save_reports

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "csv_generator_v3.py"
spec = importlib.util.spec_from_file_location("csv_generator_v3", SCRIPT)
exporter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exporter)


class ReportExportTests(unittest.TestCase):
    def test_roundtrip_preserves_missing_values_and_zeros(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            metrics = {
                "evaluation_id": "test", "stage": "validation", "step": 1,
                "showdown_win_rate": None, "tournament_win_rate": 0.0,
                "tournament_wins": 0,
                "action_rates": {"fold": 0.0, "call": None},
                "actions_by_street": {"flop": {"fold": 0}},
            }
            save_reports(root, {"random": metrics}, {
                "evaluation_id": "test", "stage": "validation", "step": 1,
                "inference_mode": "deterministic",
            }, [evaluation_row(metrics)], overwrite=False)
            details = next(p for p in root.glob("*.json") if not p.name.endswith("_summary.json"))
            self.assertIsNone(json.loads(details.read_text())["random"]["showdown_win_rate"])
            # Starszy raport może pomijać część pól. Nie dopisujemy mu zer.
            (root / "legacy.json").write_text(json.dumps({"passive": {"step": 0}}))
            output = root / "export.csv"
            # -S wyłącza site-packages: eksporter działa bez pandas i bibliotek RL.
            subprocess.run([
                sys.executable, "-S", str(SCRIPT), "--input-dir", str(root),
                "--output", str(output),
            ], check=True, capture_output=True)
            with output.open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 2)
            current = next(row for row in rows if row["opponent_suite"] == "random")
            with (root / CSV_NAME).open() as file:
                original = next(csv.DictReader(file))
            for row in (original, current):
                self.assertEqual(row["showdown_win_rate"], "")
                self.assertEqual(row["tournament_win_rate"], "0.0")
                self.assertEqual(row["tournament_wins"], "0")
                self.assertEqual(row["fold_rate"], "0.0")
                self.assertEqual(row["call_rate"], "")
            self.assertEqual(current["street_flop_fold"], "0")
            legacy = next(row for row in rows if row["opponent_suite"] == "passive")
            self.assertEqual(legacy["street_flop_fold"], "")
            self.assertEqual(legacy["tournament_win_rate"], "")

    def test_invalid_json_preserves_existing_export(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "export.csv"
            output.write_text("existing")
            (root / "broken.json").write_text("{")
            with self.assertRaises(ValueError):
                exporter.export_reports(root, output)
            self.assertEqual(output.read_text(), "existing")
