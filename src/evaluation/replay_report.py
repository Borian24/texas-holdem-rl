"""Powtórz ewaluację z zapisanego raportu *_summary.json."""

import argparse
import json
from pathlib import Path
import sys

import config
from evaluation.evaluator import INDEPENDENT_ROTATIONS
from evaluation.evaluator_dqn import DQNEvaluator
from evaluation.evaluator_iqn import IQNEvaluator
from evaluation.evaluator_ppo import PPOEvaluator
from evaluation.evaluator_sac import SACEvaluator
from experiment_provenance import apply_evaluation_settings, resolve_weights, runtime_provenance
from seeding import SEED_SCHEME_VERSION


EVALUATORS = {
    "dqn": DQNEvaluator, "iqn": IQNEvaluator, "ppo": PPOEvaluator, "sac": SACEvaluator,
}


def replay_report(report: Path, output_dir: Path | None = None):
    report = Path(report)
    payload = json.loads(report.read_text(encoding="utf-8"))
    provenance = payload.get("provenance")
    if not provenance or provenance.get("schema_version") != 1:
        raise ValueError("Raport nie zawiera obsługiwanego przepisu ewaluacji.")
    recipe = provenance["recipe"]
    if recipe["seed_scheme_version"] != SEED_SCHEME_VERSION:
        raise ValueError("Wersja schematu ziaren różni się od zapisanej w raporcie.")

    if recipe.get("action_sizing_version") != config.ACTION_SIZING_VERSION:
        raise ValueError("Raport używa innej wersji wielkości podbić. Odtwórz go w pierwotnej wersji kodu.")

    learner = resolve_weights(report, provenance["model"])
    baseline = resolve_weights(report, provenance["baseline"])
    previous = provenance["code"]
    current = runtime_provenance()
    if (previous.get("git_commit") != current["git_commit"]
            or previous.get("git_dirty") is not False
            or current.get("git_dirty") is not False):
        print("Uwaga: porównaj kod z wersją używaną w pierwotnej ewaluacji.", file=sys.stderr)
    if any(previous.get(key) != current[key] for key in ("python", "dependencies", "platform")):
        print("Uwaga: środowisko wykonania różni się od zapisanego w raporcie.", file=sys.stderr)

    with apply_evaluation_settings(recipe["settings"]):
        evaluator = EVALUATORS[payload["algorithm"]](
            num_tournaments=recipe["num_tournaments"],
            model_path=learner or "model.pth",
            baseline_model_path=baseline,
            training_phase=payload["training_phase"],
            report_dir=output_dir or report.parent,
            inference_mode=recipe["inference_mode"],
            rotation_scheme=recipe.get("rotation_scheme", INDEPENDENT_ROTATIONS),
            training_run_id=provenance["training_run_id"],
            training_seed=provenance["training_seed"],
            training_session_id=provenance["training_session_id"],
            model_step=provenance["model"]["created_step"] if learner else None,
            model_session_id=provenance["model"].get("training_session_id") if learner else None,
        )
        return evaluator.evaluate(
            suites=tuple(payload["suites"]), stage=payload["stage"], step=payload["step"],
            seed_base=recipe["seed_base"], learner_mode=payload["learner_mode"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        replay_report(args.report, args.output_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Błąd odtwarzania ewaluacji: {error}\n")


if __name__ == "__main__":
    main()
