#!/usr/bin/env python3
"""Example: Preprocess a text classification dataset (IMDB reviews).

Demonstrates the full preprocessing pipeline for an NLP text classification
task, including schema inspection, text length filtering, train/test splitting,
and optional tokenization.

Usage:
    python examples/text_classification_preprocessing.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import load_dataset

from src.preprocessing.column_transforms import ColumnTransformer
from src.preprocessing.filter_transform import FilterTransform
from src.preprocessing.format_setter import FormatSetter
from src.preprocessing.map_transform import MapTransform
from src.preprocessing.schema_inspector import SchemaInspector
from src.preprocessing.split_shuffle_select import SplitShuffleSelect
from src.utils.logging_config import setup_logging

logger = setup_logging("INFO")


def main() -> None:
    # Load a subset of the IMDB dataset
    logger.info("Loading IMDB dataset...")
    dataset = load_dataset("stanfordnlp/imdb", split="train[:2000]")

    # Step 1: Inspect the raw schema
    logger.info("=" * 50)
    logger.info("STEP 1: Inspect Raw Schema")
    inspector = SchemaInspector(dataset)
    inspector.print_summary(num_samples=2)

    # Step 2: Apply column transformations
    logger.info("=" * 50)
    logger.info("STEP 2: Column Transformations")
    ct = ColumnTransformer(dataset)
    dataset = ct.rename_column("text", "review")
    logger.info("Columns after rename: %s", dataset.column_names)

    # Step 3: Apply map function to add a text_length column
    logger.info("=" * 50)
    logger.info("STEP 3: Map Transform (add text_length column)")
    mt = MapTransform(dataset)
    dataset = mt.apply(
        function=lambda x: {"text_length": len(x["review"])},
        desc="Computing review lengths",
    )
    logger.info("Columns after map: %s", dataset.column_names)
    logger.info(
        "Text length stats: min=%d, max=%d",
        min(dataset["text_length"]),
        max(dataset["text_length"]),
    )

    # Step 4: Filter out very short reviews
    logger.info("=" * 50)
    logger.info("STEP 4: Filter (remove short reviews)")
    ft = FilterTransform(dataset)
    dataset = ft.filter_by_length("review", min_length=100)

    # Step 5: Split into train/test and shuffle
    logger.info("=" * 50)
    logger.info("STEP 5: Train/Test Split")
    sss = SplitShuffleSelect(dataset)
    splits = sss.train_test_split(
        test_size=0.2,
        seed=42,
        stratify_by_column="label",
    )
    logger.info("Train: %d rows", splits["train"].num_rows)
    logger.info("Test:  %d rows", splits["test"].num_rows)

    # Step 6: Set output format
    logger.info("=" * 50)
    logger.info("STEP 6: Set Output Format")
    # Using numpy format as a demonstration (torch would require PyTorch installed)
    fs = FormatSetter(splits["train"])
    fs.set_format(format_type="numpy", columns=["label"])
    logger.info("Train format: %s", splits["train"].format)

    # Verify we can access data
    sample = splits["train"][0]
    logger.info("Sample from formatted train set: label=%s", sample["label"])

    logger.info("=" * 50)
    logger.info("Preprocessing complete!")


if __name__ == "__main__":
    main()
