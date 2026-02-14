#!/usr/bin/env python3
"""Run the full dataset preprocessing pipeline from a YAML configuration.

Usage:
    python scripts/run_pipeline.py --config config/default.yaml
    python scripts/run_pipeline.py --config config/text_classification.yaml
    python scripts/run_pipeline.py --dataset imdb --split train[:1000] --test-size 0.2
    python scripts/run_pipeline.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml
from datasets import load_dataset

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import PipelineConfig, run_pipeline
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load a YAML configuration file.

    Args:
        config_path: Path to the YAML config file.

    Returns:
        Parsed configuration dictionary.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(path) as f:
        return yaml.safe_load(f)


def build_pipeline_config(raw_config: dict) -> PipelineConfig:
    """Build a PipelineConfig from a raw YAML configuration dict.

    Args:
        raw_config: Parsed YAML configuration.

    Returns:
        PipelineConfig instance.
    """
    columns_cfg = raw_config.get("columns", {})
    map_cfg = raw_config.get("map", {})
    filter_cfg = raw_config.get("filter", {})
    split_cfg = raw_config.get("split", {})
    format_cfg = raw_config.get("format", {})

    # Build filter function from config
    filter_fn = None
    if filter_cfg.get("enabled"):
        min_len = filter_cfg.get("min_text_length")
        max_len = filter_cfg.get("max_text_length")

        if min_len is not None or max_len is not None:
            def make_filter(min_l, max_l):
                def _filter(example):
                    # Find the first string column for length filtering
                    for val in example.values():
                        if isinstance(val, str):
                            length = len(val)
                            if min_l is not None and length < min_l:
                                return False
                            if max_l is not None and length > max_l:
                                return False
                            return True
                    return True
                return _filter

            filter_fn = make_filter(min_len, max_len)

    # Build map function from config (add text length column as example)
    map_fn = None
    if map_cfg.get("enabled"):
        def add_text_length(example):
            for key, val in example.items():
                if isinstance(val, str):
                    example["text_length"] = len(val)
                    break
            return example

        map_fn = add_text_length

    return PipelineConfig(
        rename_columns=columns_cfg.get("rename", {}),
        remove_columns=columns_cfg.get("remove", []),
        flatten=columns_cfg.get("flatten", False),
        map_function=map_fn,
        map_batched=map_cfg.get("batched", False),
        map_batch_size=map_cfg.get("batch_size", 1000),
        map_remove_columns=map_cfg.get("remove_columns") or None,
        filter_function=filter_fn,
        filter_batched=filter_cfg.get("batched", False),
        test_size=split_cfg.get("test_size"),
        shuffle=split_cfg.get("shuffle", True),
        shuffle_seed=split_cfg.get("seed", 42),
        stratify_by_column=split_cfg.get("stratify_by"),
        output_format=format_cfg.get("type"),
        output_columns=format_cfg.get("columns"),
        num_proc=raw_config.get("num_proc"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a YAML configuration file",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="HuggingFace dataset name (overrides config)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Dataset split to load (overrides config)",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=None,
        help="Test split fraction (overrides config)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (overrides config)",
    )
    parser.add_argument(
        "--output-format",
        type=str,
        default=None,
        choices=["torch", "tensorflow", "numpy", "jax", "pandas", "arrow"],
        help="Output format (overrides config)",
    )
    parser.add_argument(
        "--num-proc",
        type=int,
        default=None,
        help="Number of parallel processes (overrides config)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level",
    )

    args = parser.parse_args()
    setup_logging(args.log_level)

    # Load configuration
    if args.config:
        raw_config = load_config(args.config)
    else:
        raw_config = {
            "dataset": {"name": "stanfordnlp/imdb", "split": "train[:1000]"},
            "columns": {},
            "map": {},
            "filter": {},
            "split": {"test_size": 0.2, "shuffle": True, "seed": 42},
            "format": {},
        }

    # Apply CLI overrides
    ds_cfg = raw_config.setdefault("dataset", {})
    if args.dataset:
        ds_cfg["name"] = args.dataset
    if args.split:
        ds_cfg["split"] = args.split
    if args.test_size is not None:
        raw_config.setdefault("split", {})["test_size"] = args.test_size
    if args.seed is not None:
        raw_config.setdefault("split", {})["seed"] = args.seed
    if args.output_format:
        raw_config.setdefault("format", {})["type"] = args.output_format
    if args.num_proc is not None:
        raw_config["num_proc"] = args.num_proc

    # Load dataset
    dataset_name = ds_cfg.get("name", "stanfordnlp/imdb")
    dataset_split = ds_cfg.get("split", "train[:1000]")
    logger.info("Loading dataset '%s' (split='%s')", dataset_name, dataset_split)
    dataset = load_dataset(dataset_name, split=dataset_split)

    # Build pipeline config and run
    pipeline_config = build_pipeline_config(raw_config)
    result = run_pipeline(dataset, pipeline_config)

    # Report results
    if hasattr(result, "num_rows"):
        logger.info("Final dataset: %d rows, columns=%s", result.num_rows, result.column_names)
    else:
        for split_name, split_ds in result.items():
            logger.info(
                "Final %s split: %d rows, columns=%s",
                split_name,
                split_ds.num_rows,
                split_ds.column_names,
            )

    logger.info("Pipeline finished successfully.")


if __name__ == "__main__":
    main()
