from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from healthcare_readmission.csv_extract import build_features_from_mimic_demo
from healthcare_readmission.demo_model import run_demo_analysis
from healthcare_readmission.exports import write_tableau_exports
from healthcare_readmission.features import infer_feature_spec
from healthcare_readmission.modeling import evaluate_predictions, fit_calibrated_model, predict_frame
from healthcare_readmission.scenario import ScenarioInputs, ScenarioSummary, run_scenario
from healthcare_readmission.validation import patient_safe_temporal_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Healthcare readmission analytics")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train")
    train.add_argument("--input", required=True)
    train.add_argument("--output-dir", required=True)

    prepare = subparsers.add_parser("prepare-csv")
    prepare.add_argument("--input-dir", required=True)
    prepare.add_argument("--output", required=True)

    demo = subparsers.add_parser("run-demo")
    demo.add_argument("--features", required=True)
    demo.add_argument("--output-dir", required=True)

    export = subparsers.add_parser("export-tableau")
    export.add_argument("--predictions", required=True)
    export.add_argument("--scenario", required=True)
    export.add_argument("--output-dir", required=True)

    args = parser.parse_args()
    if args.command == "train":
        _train(args)
    elif args.command == "prepare-csv":
        _prepare_csv(args)
    elif args.command == "run-demo":
        _run_demo(args)
    elif args.command == "export-tableau":
        _export_tableau(args)


def _train(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input, parse_dates=["admit_time", "discharge_time"])
    split = patient_safe_temporal_split(df)
    spec = infer_feature_spec(df)
    model = fit_calibrated_model(split, spec)
    predictions = predict_frame(model, split.test, spec)
    report = evaluate_predictions(predictions)
    scenario = run_scenario(predictions, ScenarioInputs())

    predictions.to_csv(output_dir / "predictions.csv", index=False)
    pd.DataFrame([report.__dict__]).to_csv(output_dir / "evaluation.csv", index=False)
    pd.DataFrame([scenario.__dict__]).to_csv(output_dir / "scenario_summary.csv", index=False)


def _prepare_csv(args: argparse.Namespace) -> None:
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features = build_features_from_mimic_demo(args.input_dir)
    features.to_csv(output_path, index=False)


def _run_demo(args: argparse.Namespace) -> None:
    report = run_demo_analysis(args.features, args.output_dir)
    print(report)


def _export_tableau(args: argparse.Namespace) -> None:
    predictions = pd.read_csv(args.predictions)
    scenario_row = pd.read_csv(args.scenario).iloc[0].to_dict()
    scenario = ScenarioSummary(**scenario_row)
    write_tableau_exports(predictions, scenario, args.output_dir)


if __name__ == "__main__":
    main()
