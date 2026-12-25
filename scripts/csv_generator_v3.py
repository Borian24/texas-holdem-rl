"""Eksport szczegółowych raportów JSON z zachowaniem brakujących pomiarów."""

import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

# Umożliwia uruchomienie skryptu bez instalacji pakietu i bez PYTHONPATH.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluation.report_schema import evaluation_row

INPUT_DIR = Path("checkpoints/sac/phase2_selfplay_sac_seed_22002/evaluations_top10")
OUTPUT_FILE = INPUT_DIR / "evaluations_v3.csv"


def flatten_evaluation_data(filepath):
    """Obsłuż raporty według rywala, pomijając odrębne podsumowania."""
    path = Path(filepath)
    if path.name.endswith("_summary.json"):
        return []
    with path.open(encoding="utf-8") as source:
        data = json.load(source)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: raport musi być słownikiem zestawów przeciwników.")
    rows = []
    for suite, metrics in data.items():
        if not isinstance(metrics, dict):
            raise ValueError(f"{path}: niepoprawne metryki zestawu {suite}.")
        row = evaluation_row(metrics, detailed=True)
        row.setdefault("opponent_suite", suite)
        rows.append(row)
    return rows


def export_reports(input_dir, output_file):
    """Zbuduj cały eksport przed podmianą docelowego pliku."""
    source = Path(input_dir)
    target = Path(output_file)
    if not source.is_dir():
        raise FileNotFoundError(f"Brak katalogu raportów: {source}")
    rows = []
    for path in sorted(source.glob("*.json")):
        rows.extend(flatten_evaluation_data(path))
    if not rows:
        raise ValueError("Brak szczegółowych raportów do eksportu.")

    rows.sort(key=lambda row: (
        str(row.get("stage") or ""),
        float(row["step"]) if row.get("step") is not None else -1,
        str(row.get("opponent_suite") or ""),
    ))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=target.parent, delete=False
        ) as output:
            temporary = Path(output.name)
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            # csv zapisuje None i brakujące pola jako puste komórki.
            writer.writerows(rows)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT_DIR)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.input_dir / OUTPUT_FILE.name
    try:
        count = export_reports(args.input_dir, output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Błąd eksportu: {error}\n")
    print(f"Zapisano {count} wierszy w {output}")


if __name__ == "__main__":
    main()
