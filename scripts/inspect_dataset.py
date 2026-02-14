#!/usr/bin/env python3
"""Inspect a HuggingFace dataset's schema, features, and sample data.

A standalone utility for Step 1 of the preprocessing workflow.

Usage:
    python scripts/inspect_dataset.py --dataset imdb
    python scripts/inspect_dataset.py --dataset imdb --split test --samples 10
    python scripts/inspect_dataset.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing.schema_inspector import SchemaInspector
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="HuggingFace dataset name or local path",
    )
    parser.add_argument(
        "--config-name",
        type=str,
        default=None,
        help="Dataset configuration name (if applicable)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train[:100]",
        help="Split to inspect (default: train[:100])",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=5,
        help="Number of sample rows to display (default: 5)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )

    args = parser.parse_args()
    setup_logging(args.log_level)

    logger.info("Loading dataset '%s' (split='%s')", args.dataset, args.split)
    ds = load_dataset(args.dataset, name=args.config_name, split=args.split)

    inspector = SchemaInspector(ds)
    inspector.print_summary(num_samples=args.samples)


if __name__ == "__main__":
    main()
