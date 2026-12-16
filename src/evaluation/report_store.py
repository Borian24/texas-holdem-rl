"""Wspólny zapis raportów JSON, prób turniejowych JSONL i wierszy CSV."""

import csv
import json
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

# Starsze zestawienia nie zawierają identyfikatora ani czasu rozpoczęcia.
CSV_NAME = "evaluations_v4.csv"


@contextmanager
def _report_lock(directory: Path):
    """Serializuj zapis do wspólnego CSV także przy równoległych ewaluacjach."""
    with (directory / ".evaluations.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        # Zamknięcie pliku zwalnia blokadę również po wyjątku.
        yield


def save_reports(
    directory: Path, details: dict, summary: dict, rows: list[dict], *,
    overwrite: bool, tournament_trials=None,
):
    """Zastąpienie wymaga zgodności identyfikatora, etapu, kroku i trybu."""
    directory.mkdir(parents=True, exist_ok=True)
    uid = summary["evaluation_id"]
    name = f"{summary['stage']}_step_{summary['step']:09d}_{summary['inference_mode']}_{uid}"
    trial_name = f"{name}_tournaments.jsonl"
    if tournament_trials is not None:
        summary = {**summary, "tournament_trials_file": trial_name}
    reports = {f"{name}.json": details, f"{name}_summary.json": summary}
    csv_path = directory / CSV_NAME

    # Najpierw przygotuj wszystkie dane poza docelowymi plikami. Błąd
    # serializacji nie powinien zostawić w CSV wpisu bez szczegółów.
    with TemporaryDirectory(dir=directory) as tmp:
        staging = Path(tmp)
        for filename, payload in reports.items():
            with (staging / filename).open("w", encoding="utf-8") as file:
                json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=False)

        filenames = list(reports)
        if tournament_trials is not None:
            with (staging / trial_name).open("w", encoding="utf-8") as file:
                for trial in tournament_trials:
                    file.write(json.dumps(trial, ensure_ascii=False, allow_nan=False) + "\n")
            filenames.append(trial_name)

        with _report_lock(directory):
            existing = {
                p.name for p in directory.glob(f"*_{uid}*")
                if p.suffix in {".json", ".jsonl"}
            }
            if existing and not overwrite:
                raise FileExistsError(f"Ewaluacja {uid} już istnieje.")
            if overwrite:
                if not existing:
                    raise FileNotFoundError(f"Brak raportu ewaluacji {uid}.")
                # Raport zapisany starszą wersją może jeszcze nie mieć JSONL.
                if not set(reports) <= existing <= set(filenames):
                    raise ValueError("Niekompletne raporty lub inny etap, krok albo tryb.")

            # Jedna ewaluacja może mieć kilka wierszy, po jednym na zestaw
            # przeciwników. Przy zmianie zestawów usuń także nieaktualne wiersze.
            found = False
            with (staging / CSV_NAME).open("w", newline="", encoding="utf-8") as output:
                writer = csv.DictWriter(output, fieldnames=list(rows[0]))
                writer.writeheader()
                if csv_path.exists():
                    with csv_path.open(newline="", encoding="utf-8") as source:
                        reader = csv.DictReader(source)
                        if reader.fieldnames != writer.fieldnames:
                            raise ValueError(f"Niezgodny nagłówek {CSV_NAME}.")
                        for row in reader:
                            if row["evaluation_id"] == uid:
                                found = True
                            else:
                                writer.writerow(row)
                if found != overwrite:
                    raise ValueError(f"Niespójne pliki CSV i JSON dla ewaluacji {uid}.")
                writer.writerows(rows)

            # CSV publikujemy na końcu. Jeżeli podmiana któregoś pliku się
            # nie uda, przywróć poprzednie JSON-y lub usuń nowe.
            published = []
            try:
                for filename in filenames:
                    target = directory / filename
                    if filename in existing:
                        shutil.copyfile(target, staging / (filename + ".bak"))
                    (staging / filename).replace(target)
                    published.append(target)
                (staging / CSV_NAME).replace(csv_path)
            except OSError:
                for target in published:
                    if target.name in existing:
                        (staging / (target.name + ".bak")).replace(target)
                    else:
                        target.unlink()
                raise
