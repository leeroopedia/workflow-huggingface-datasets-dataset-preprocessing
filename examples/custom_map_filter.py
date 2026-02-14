#!/usr/bin/env python3
"""Example: Custom map and filter operations.

Demonstrates how to use the map and filter modules independently for
advanced preprocessing scenarios including batched processing, multi-column
operations, and chained transformations.

Usage:
    python examples/custom_map_filter.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datasets import Dataset

from src.preprocessing.filter_transform import FilterTransform
from src.preprocessing.map_transform import MapTransform
from src.utils.logging_config import setup_logging

logger = setup_logging("INFO")


def main() -> None:
    # Create a synthetic dataset for demonstration
    data = {
        "text": [
            "This is a short sentence.",
            "Machine learning is transforming the way we process and understand data across industries.",
            "Hello!",
            "The Hugging Face datasets library provides efficient tools for loading and preprocessing data.",
            "OK",
            "Natural language processing enables computers to understand human language in useful ways.",
        ],
        "category": ["greeting", "ml", "greeting", "ml", "greeting", "ml"],
        "score": [0.5, 0.9, 0.1, 0.85, 0.05, 0.95],
    }
    dataset = Dataset.from_dict(data)
    logger.info("Created synthetic dataset: %d rows", dataset.num_rows)

    # Map: Add word count and uppercase columns
    logger.info("--- Map: Adding word_count and text_upper columns ---")
    mt = MapTransform(dataset)
    dataset = mt.apply(
        function=lambda x: {
            "word_count": len(x["text"].split()),
            "text_upper": x["text"].upper(),
        },
        desc="Adding derived columns",
    )
    logger.info("Columns: %s", dataset.column_names)
    for i in range(len(dataset)):
        logger.info(
            "  [%d] word_count=%d, text=%s",
            i,
            dataset[i]["word_count"],
            dataset[i]["text"][:50],
        )

    # Filter: Keep only ML-related entries with score > 0.8
    logger.info("--- Filter: Keep ML entries with score > 0.8 ---")
    ft = FilterTransform(dataset)
    dataset = ft.apply(
        function=lambda x: x["category"] == "ml" and x["score"] > 0.8,
        desc="Filtering by category and score",
    )
    logger.info("Remaining rows: %d", dataset.num_rows)
    for i in range(len(dataset)):
        logger.info(
            "  [%d] category=%s, score=%s, text=%s",
            i,
            dataset[i]["category"],
            dataset[i]["score"],
            dataset[i]["text"][:50],
        )

    # Batched map: Process in batches for efficiency
    logger.info("--- Batched Map: Normalize scores ---")
    mt2 = MapTransform(dataset)
    dataset = mt2.apply(
        function=lambda batch: {
            "score_normalized": [
                (s - min(batch["score"])) / (max(batch["score"]) - min(batch["score"]) + 1e-8)
                for s in batch["score"]
            ]
        },
        batched=True,
        batch_size=100,
        desc="Normalizing scores",
    )
    for i in range(len(dataset)):
        logger.info(
            "  [%d] score=%s, score_normalized=%s",
            i,
            dataset[i]["score"],
            dataset[i]["score_normalized"],
        )

    logger.info("Custom map/filter example complete!")


if __name__ == "__main__":
    main()
