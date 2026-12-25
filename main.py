"""Command-line entry point for SignalSight's DIP experiments and web app."""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

from config import (
    DATASETS,
    DEFAULT_SENSITIVITY,
    DEFAULT_SUBSET_PER_CLASS,
    RESULTS_DIR,
)

LOGGER = logging.getLogger("signalsight")


def _dataset_root_spec(value: str) -> Tuple[str, Path]:
    """Parse a repeatable DATASET_ID=PATH override for two-dataset runs."""
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            "Dataset roots must use DATASET_ID=PATH, for example "
            "'cifake=D:\\datasets\\cifake'."
        )
    dataset_id, path = value.split("=", 1)
    if dataset_id not in DATASETS:
        choices = ", ".join(sorted(DATASETS))
        raise argparse.ArgumentTypeError(
            f"Unknown dataset '{dataset_id}'. Choose one of: {choices}."
        )
    if not path:
        raise argparse.ArgumentTypeError("A dataset root path cannot be empty.")
    return dataset_id, Path(path).expanduser()


def _add_dataset_arguments(
    parser: argparse.ArgumentParser,
    include_root: bool = True,
    include_crop_size: bool = False,
) -> None:
    """Add the common balanced-sampling options to a dataset command."""
    parser.add_argument(
        "--dataset",
        required=True,
        choices=sorted(DATASETS),
        help="Registered dataset ID.",
    )
    if include_root:
        parser.add_argument(
            "--dataset-root",
            type=Path,
            help="Optional local dataset root, before the configured subdirectory.",
        )
    parser.add_argument(
        "--subset-per-class",
        type=int,
        default=DEFAULT_SUBSET_PER_CLASS,
        help=f"Maximum images per class (default: {DEFAULT_SUBSET_PER_CLASS}).",
    )
    parser.add_argument(
        "--full-dataset",
        action="store_true",
        help="Use every discovered image instead of the balanced subset.",
    )
    if include_crop_size:
        parser.add_argument(
            "--crop-size",
            type=int,
            help="Non-upscaled center crop in pixels (defaults to the dataset size).",
        )
        parser.add_argument(
            "--real-mode",
            choices=("crop", "downscale"),
            default="crop",
            help="BigGAN real-image framing mode (default: crop).",
        )
    parser.add_argument(
        "--jobs",
        type=int,
        default=-1,
        help="Parallel feature-extraction workers (default: all available cores).",
    )
    parser.add_argument(
        "--reencode-jpeg-quality",
        type=int,
        metavar="QUALITY",
        help=(
            "Round-trip both classes through JPEG at this quality before "
            "feature extraction (BigGAN defaults to 90; highres_faces is opt-in)."
        ),
    )


def _validate_reencode_quality(dataset_id: str, quality: Optional[int]) -> None:
    """Validate opt-in JPEG standardization for supported profile datasets."""
    if quality is None:
        return
    if dataset_id not in {"biggan", "highres_faces", "general"}:
        raise ValueError(
            "--reencode-jpeg-quality is supported only for biggan, "
            "highres_faces, and general."
        )
    if not 0 <= quality <= 100:
        raise ValueError("--reencode-jpeg-quality must be between 0 and 100.")


def _validate_real_mode(dataset_id: str, real_mode: str) -> None:
    if dataset_id != "biggan" and real_mode != "crop":
        raise ValueError("--real-mode is supported only for biggan.")


def _effective_jpeg_quality(dataset_id: str, quality: Optional[int]) -> Optional[int]:
    return 90 if dataset_id in {"biggan", "general"} and quality is None else quality


def _print_biggan_commands(real_mode: str, quality: int) -> None:
    common = (
        f"--dataset biggan --real-mode {real_mode} "
        f"--reencode-jpeg-quality {quality}"
    )
    print("\nExact commands:")
    print("Train and save a separate variant:")
    print(f"python main.py train {common}")
    print("Replace the active model only when explicitly intended:")
    print(f"python main.py train {common} --set-active")
    print("Run the matching source and processed-image audits:")
    print(f"python main.py audit {common}")


def build_parser() -> argparse.ArgumentParser:
    """Create the public command-line interface."""
    parser = argparse.ArgumentParser(
        prog="signalsight",
        description=(
            "Estimate image-origin signals using classical DIP and machine learning; "
            "CIFAKE also has a deep-learning baseline."
        ),
    )
    commands = parser.add_subparsers(dest="command")

    download = commands.add_parser(
        "download",
        help="Download a registered dataset.",
    )
    download.add_argument("--dataset", required=True, choices=sorted(DATASETS))

    extract = commands.add_parser(
        "extract",
        help="Extract and cache a dataset's DIP feature table.",
    )
    _add_dataset_arguments(extract, include_crop_size=True)

    train = commands.add_parser(
        "train",
        help="Tune classical models, evaluate the held-out split, and save a model.",
    )
    _add_dataset_arguments(train, include_crop_size=True)
    train.add_argument(
        "--set-active",
        action="store_true",
        help="Replace BigGAN's active model; by default training saves a variant only.",
    )
    train.add_argument(
        "--holdout-generator",
        help="For general profile only: train without this generator and test on it.",
    )
    train.add_argument(
        "--search-jobs",
        type=int,
        default=1,
        help="Parallel GridSearchCV jobs (default: 1).",
    )

    deep_train = commands.add_parser(
        "train-deep",
        help="Train the CIFAKE CNN using its official train/test split.",
    )
    deep_train.add_argument("--dataset", choices=("cifake",), default="cifake")
    deep_train.add_argument(
        "--dataset-root",
        type=Path,
        help="Optional local CIFAKE root, before the configured root subdirectory.",
    )
    deep_train.add_argument(
        "--subset-per-class",
        type=int,
        default=DEFAULT_SUBSET_PER_CLASS,
        help=f"Maximum training images per class (default: {DEFAULT_SUBSET_PER_CLASS}).",
    )
    deep_train.add_argument(
        "--full-dataset",
        action="store_true",
        help="Use every official CIFAKE training image.",
    )
    deep_train.add_argument(
        "--epochs",
        type=int,
        default=8,
        help="Training epochs (default: 8).",
    )
    deep_train.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Training batch size (default: 128).",
    )

    evaluate = commands.add_parser(
        "evaluate",
        help="Show saved held-out metrics and generate dataset evaluation plots.",
    )
    evaluate.add_argument("--dataset", required=True, choices=sorted(DATASETS))

    experiments = commands.add_parser(
        "experiments",
        help="Run both datasets, feature ablations, resolution, and transfer studies.",
    )
    experiments.add_argument(
        "--subset-per-class",
        type=int,
        default=DEFAULT_SUBSET_PER_CLASS,
        help=f"Maximum images per class (default: {DEFAULT_SUBSET_PER_CLASS}).",
    )
    experiments.add_argument(
        "--full-dataset",
        action="store_true",
        help=(
            "Use every discovered image; this may require substantial time "
            "and memory."
        ),
    )
    experiments.add_argument(
        "--jobs",
        type=int,
        default=-1,
        help="Parallel feature-extraction workers (default: all available cores).",
    )
    experiments.add_argument(
        "--search-jobs",
        type=int,
        default=1,
        help="Parallel GridSearchCV jobs (default: 1).",
    )
    experiments.add_argument(
        "--dataset-root",
        action="append",
        type=_dataset_root_spec,
        metavar="DATASET_ID=PATH",
        help="Optional local root; repeat once for each dataset.",
    )

    predict = commands.add_parser(
        "predict",
        help="Classify one image using a saved dataset-specific model.",
    )
    predict.add_argument("--image", required=True, type=Path)
    predict.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    predict.add_argument(
        "--sensitivity",
        choices=("high_recall", "balanced"),
        default=DEFAULT_SENSITIVITY,
        help="Choose the validation-calibrated decision operating point.",
    )

    external_test = commands.add_parser(
        "external-test",
        help="Evaluate saved profiles on a small user-supplied external image set.",
    )
    external_test.add_argument(
        "--dir",
        dest="external_dir",
        type=Path,
        required=True,
        help="Folder containing real/ and ai/ subfolders.",
    )
    external_test.add_argument(
        "--sensitivity",
        choices=("balanced", "high_recall"),
        default=DEFAULT_SENSITIVITY,
        help="Decision operating point (default: balanced).",
    )

    diagnostics = commands.add_parser(
        "diagnostics",
        help="Measure robustness, frequency ablations, and benchmark failures.",
    )
    diagnostics.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    diagnostics.add_argument("--dataset-root", type=Path)
    diagnostics.add_argument(
        "--samples-per-class",
        type=int,
        default=50,
        help="Balanced diagnostic sample limit per class (default: 50).",
    )
    diagnostics.add_argument(
        "--subset-per-class",
        type=int,
        default=DEFAULT_SUBSET_PER_CLASS,
        help="Training records used to reproduce the BigGAN held-out split.",
    )

    audit = commands.add_parser(
        "audit",
        help="Audit source metadata and shortcut baselines.",
    )
    audit.add_argument("--dataset", required=True, choices=("biggan", "general"))
    audit.add_argument(
        "--dataset-root",
        type=Path,
        help="Optional local dataset root, before the configured root subdirectory.",
    )
    audit.add_argument(
        "--real-mode",
        choices=("crop", "downscale"),
        default="crop",
        help="BigGAN real-image framing mode (default: crop).",
    )
    audit.add_argument(
        "--reencode-jpeg-quality",
        type=int,
        default=90,
        metavar="QUALITY",
        help="JPEG round-trip quality for both classes (default: 90).",
    )

    serve = commands.add_parser("serve", help="Run the SignalSight web application.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")
    return parser


def _load_records(args: argparse.Namespace):
    """Load a deterministic balanced image sample for one dataset command."""
    from src.dataset import load_dataset

    subset_per_class = args.subset_per_class
    if args.dataset == "general" and subset_per_class == DEFAULT_SUBSET_PER_CLASS:
        subset_per_class = 3000
    return load_dataset(
        args.dataset,
        dataset_root=args.dataset_root,
        subset_per_class=subset_per_class,
        full_dataset=args.full_dataset,
        split="train",
    )


def _run_download(args: argparse.Namespace) -> int:
    from src.download_data import download_dataset

    path = download_dataset(args.dataset)
    print(f"{DATASETS[args.dataset].name} is available at: {path}")
    return 0


def _run_extract(args: argparse.Namespace) -> int:
    from src.dataset import summarize_dataset
    from src.experiments import extract_feature_table

    _validate_reencode_quality(args.dataset, args.reencode_jpeg_quality)
    _validate_real_mode(args.dataset, args.real_mode)
    records = _load_records(args)
    crop_size = args.crop_size or DATASETS[args.dataset].image_size
    jpeg_quality = _effective_jpeg_quality(
        args.dataset,
        args.reencode_jpeg_quality,
    )
    features, _, groups = extract_feature_table(
        args.dataset,
        records,
        crop_size,
        n_jobs=args.jobs,
        reencode_jpeg_quality=jpeg_quality,
        real_mode=args.real_mode,
    )
    report_path = RESULTS_DIR / args.dataset / "source_distribution.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(summarize_dataset(records), indent=2),
        encoding="utf-8",
    )
    print(
        f"Extracted {len(features)} images × {len(features.columns)} features "
        f"at {crop_size}px ({len(groups)} feature groups)."
    )
    print(f"Feature cache: features/{args.dataset}/")
    print(f"Source report: {report_path}")
    return 0


def _run_train(args: argparse.Namespace) -> int:
    from src.experiments import run_dataset_evaluation
    from src.reporting import record_reencode_jpeg_comparison

    _validate_reencode_quality(args.dataset, args.reencode_jpeg_quality)
    _validate_real_mode(args.dataset, args.real_mode)
    if args.set_active and args.dataset != "biggan":
        raise ValueError("--set-active is supported only for BigGAN.")
    records = _load_records(args)
    crop_size = args.crop_size or DATASETS[args.dataset].image_size
    jpeg_quality = _effective_jpeg_quality(
        args.dataset,
        args.reencode_jpeg_quality,
    )
    if args.dataset == "general":
        from src.general_training import run_general_generator_evaluation

        quality = 90 if jpeg_quality is None else jpeg_quality
        result = run_general_generator_evaluation(
            records,
            crop_size=crop_size,
            jpeg_quality=quality,
            holdout_generator=args.holdout_generator,
            leave_one_out=args.holdout_generator is None,
            n_jobs=args.jobs,
        )
        print(json.dumps(result, indent=2))
        print("\nExact commands:")
        print(
            "python main.py train --dataset general "
            "--reencode-jpeg-quality 90"
        )
        print(
            "python main.py train --dataset general "
            "--holdout-generator SDXL --reencode-jpeg-quality 90"
        )
        print(
            "python main.py audit --dataset general "
            "--reencode-jpeg-quality 90"
        )
        return 0
    if args.dataset == "highres_faces" and jpeg_quality is not None:
        baseline = run_dataset_evaluation(
            args.dataset,
            records,
            crop_size,
            n_jobs=args.jobs,
            search_jobs=args.search_jobs,
        )
        reencoded = run_dataset_evaluation(
            args.dataset,
            records,
            crop_size,
            n_jobs=args.jobs,
            search_jobs=args.search_jobs,
            reencode_jpeg_quality=jpeg_quality,
        )
        report_path = record_reencode_jpeg_comparison(
            args.dataset,
            args.reencode_jpeg_quality,
            baseline,
            reencoded,
        )
        print(
            json.dumps(
                {
                    "before": baseline,
                    "after": reencoded,
                    "comparison_report": str(report_path),
                },
                indent=2,
            )
        )
        print(
            f"python main.py train --dataset {args.dataset} "
            f"--reencode-jpeg-quality {jpeg_quality}"
        )
        return 0

    result = run_dataset_evaluation(
        args.dataset,
        records,
        crop_size,
        n_jobs=args.jobs,
        search_jobs=args.search_jobs,
        reencode_jpeg_quality=jpeg_quality,
        real_mode=args.real_mode,
        set_active=args.set_active,
    )
    print(json.dumps(result, indent=2))
    if args.dataset == "biggan":
        _print_biggan_commands(args.real_mode, int(jpeg_quality))
    return 0


def _run_audit(args: argparse.Namespace) -> int:
    if args.dataset == "general":
        from src.general_audit import run_general_audit
        from src.dataset import load_dataset

        records = load_dataset(
            args.dataset,
            dataset_root=args.dataset_root,
            subset_per_class=None,
            full_dataset=True,
            split="train",
        )
        report = run_general_audit(
            records,
            jpeg_quality=args.reencode_jpeg_quality,
        )
        print(json.dumps(report, indent=2))
        print("\nExact commands:")
        print(
            "python main.py audit --dataset general "
            "--reencode-jpeg-quality 90"
        )
        print(
            "python main.py train --dataset general "
            "--reencode-jpeg-quality 90"
        )
        print(
            "python main.py train --dataset general "
            "--holdout-generator SDXL --reencode-jpeg-quality 90"
        )
        return 0

    from src.audit import run_bias_audit, run_processed_biggan_audit
    from src.dataset import load_dataset

    _validate_real_mode(args.dataset, args.real_mode)
    _validate_reencode_quality(args.dataset, args.reencode_jpeg_quality)
    records = load_dataset(
        args.dataset,
        dataset_root=args.dataset_root,
        subset_per_class=None,
        full_dataset=True,
        split="train",
    )
    metadata_report = run_bias_audit(args.dataset, records)
    processed_report = run_processed_biggan_audit(
        records,
        real_mode=args.real_mode,
        jpeg_quality=args.reencode_jpeg_quality,
    )
    print(
        json.dumps(
            {
                "source_metadata_audit": metadata_report,
                "processed_image_audit": processed_report,
            },
            indent=2,
        )
    )
    if processed_report["warning"]:
        print(
            "\n"
            "!!!!!!!!!!!!!!!! PROCESSED SHORTCUT WARNING !!!!!!!!!!!!!!!!\n"
            "At least one processed-image shortcut baseline exceeded 65% accuracy. "
            "Review results/biggan/audit_processed.md before interpreting model "
            "metrics.\n"
            "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
        )
    _print_biggan_commands(args.real_mode, args.reencode_jpeg_quality)
    return 0


def _run_deep_train(args: argparse.Namespace) -> int:
    from src.deep_learning import train_cifake_cnn

    result = train_cifake_cnn(
        dataset_root=args.dataset_root,
        subset_per_class=args.subset_per_class,
        full_dataset=args.full_dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    print(json.dumps(result, indent=2))
    return 0


def _run_evaluate(args: argparse.Namespace) -> int:
    from src.visualize import plot_dataset_evaluation, plot_random_forest_importance

    metrics_path = RESULTS_DIR / args.dataset / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"Saved metrics were not found at {metrics_path}. "
            f"Run `python main.py train --dataset {args.dataset}` first."
        )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    plots = plot_dataset_evaluation(args.dataset)
    importance_path = (
        RESULTS_DIR / args.dataset / "random_forest_feature_importance.csv"
    )
    if importance_path.is_file():
        plots["feature_importance"] = plot_random_forest_importance(args.dataset)
    print(json.dumps(metrics, indent=2))
    for name, path in plots.items():
        print(f"{name}: {path}")
    return 0


def _run_experiments(args: argparse.Namespace) -> int:
    from src.dataset import load_dataset
    from src.experiments import extract_feature_table, run_all_experiments
    from src.reporting import write_experiment_summary
    from src.visualize import (
        plot_average_spectra,
        plot_feature_embedding,
        plot_saved_analysis,
    )

    dataset_ids = ("cifake", "highres_faces")
    roots: Dict[str, Path] = dict(args.dataset_root or [])
    for dataset_id in roots:
        if dataset_id not in dataset_ids:
            raise ValueError(f"Dataset '{dataset_id}' is not part of this comparison.")

    result = run_all_experiments(
        dataset_ids=dataset_ids,
        dataset_roots=roots or None,
        subset_per_class=args.subset_per_class,
        full_dataset=args.full_dataset,
        n_jobs=args.jobs,
        search_jobs=args.search_jobs,
    )

    records_by_dataset = {
        dataset_id: load_dataset(
            dataset_id,
            dataset_root=roots.get(dataset_id),
            subset_per_class=args.subset_per_class,
            full_dataset=args.full_dataset,
            split="train",
        )
        for dataset_id in dataset_ids
    }
    for dataset_id, records in records_by_dataset.items():
        features, labels, _ = extract_feature_table(
            dataset_id,
            records,
            DATASETS[dataset_id].image_size,
            n_jobs=args.jobs,
        )
        plot_feature_embedding(features, labels, dataset_id)
    plot_average_spectra(
        records_by_dataset,
        {dataset_id: DATASETS[dataset_id].image_size for dataset_id in dataset_ids},
    )
    plots = plot_saved_analysis(dataset_ids)
    summary_path = write_experiment_summary(result, dataset_ids)
    print(f"Generated {len(plots) + 3} plots.")
    print(f"Experiment summary: {summary_path}")
    return 0


def _run_predict(args: argparse.Namespace) -> int:
    from src.predict import predict_image

    result = predict_image(
        args.image,
        args.dataset,
        sensitivity=args.sensitivity,
    )
    report = {
        key: result[key]
        for key in (
            "verdict",
            "verdict_state",
            "probability",
            "confidence",
            "decision_threshold",
            "inconclusive_margin",
            "sensitivity",
            "dataset_id",
            "model",
            "model_type",
            "input_method",
            "source_size",
            "model_crop_size",
            "analysis_region",
            "reliability",
            "model_performance",
            "feature_summary",
            "disclaimer",
        )
        if key in result
    }
    print(json.dumps(report, indent=2))
    return 0


def _run_external_test(args: argparse.Namespace) -> int:
    from src.external_test import run_external_test

    report = run_external_test(args.external_dir, sensitivity=args.sensitivity)
    print(json.dumps(report, indent=2))
    print(f"External-test report: {report['report_path']}")
    return 0


def _run_diagnostics(args: argparse.Namespace) -> int:
    from src.dataset import load_dataset
    from src.diagnostics import run_model_diagnostics

    if args.samples_per_class < 1:
        raise ValueError("--samples-per-class must be positive.")
    if args.dataset == "biggan":
        if args.subset_per_class < 1:
            raise ValueError("--subset-per-class must be positive.")
        records = load_dataset(
            args.dataset,
            dataset_root=args.dataset_root,
            subset_per_class=args.subset_per_class,
            split="train",
        )
        protocol = "internal_train_holdout"
    else:
        records = load_dataset(
            args.dataset,
            dataset_root=args.dataset_root,
            subset_per_class=None,
            full_dataset=True,
            split="test",
        )
        protocol = "official_test"
    result = run_model_diagnostics(
        args.dataset,
        records,
        evaluation_protocol=protocol,
        sample_limit_per_class=args.samples_per_class,
    )
    print(json.dumps(result, indent=2))
    return 0


def _run_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "webapp.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Parse a command, run it, and return a process exit code."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    handlers = {
        "download": _run_download,
        "extract": _run_extract,
        "train": _run_train,
        "audit": _run_audit,
        "train-deep": _run_deep_train,
        "evaluate": _run_evaluate,
        "experiments": _run_experiments,
        "predict": _run_predict,
        "external-test": _run_external_test,
        "diagnostics": _run_diagnostics,
        "serve": _run_serve,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
