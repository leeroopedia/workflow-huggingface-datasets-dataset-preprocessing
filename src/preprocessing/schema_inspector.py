"""Step 1: Inspect and understand the raw dataset schema.

Examine a loaded dataset's feature schema, column names, data types, and sample
rows to understand what transformations are needed before model training.
"""

import logging
from typing import Any, Optional

from datasets import Dataset

from src.utils.validation import validate_dataset

logger = logging.getLogger(__name__)


class SchemaInspector:
    """Inspect and summarize a HuggingFace Dataset's schema and contents.

    Provides methods to examine features, column names, row counts, and sample
    data so you can decide which preprocessing steps are necessary.

    Example:
        >>> from datasets import load_dataset
        >>> ds = load_dataset("imdb", split="train[:100]")
        >>> inspector = SchemaInspector(ds)
        >>> inspector.print_summary()
    """

    def __init__(self, dataset: Dataset) -> None:
        validate_dataset(dataset)
        self.dataset = dataset

    def get_features(self) -> dict[str, Any]:
        """Return the dataset's feature schema as a dict.

        Returns:
            Dictionary mapping column names to their feature types.
        """
        return dict(self.dataset.features)

    def get_column_names(self) -> list[str]:
        """Return the list of column names.

        Returns:
            List of column name strings.
        """
        return self.dataset.column_names

    def get_num_rows(self) -> int:
        """Return the number of rows in the dataset.

        Returns:
            Integer row count.
        """
        return self.dataset.num_rows

    def get_sample(self, n: int = 5) -> list[dict[str, Any]]:
        """Return the first n examples from the dataset.

        Args:
            n: Number of examples to return. Defaults to 5.

        Returns:
            List of example dictionaries.
        """
        n = min(n, self.dataset.num_rows)
        return [self.dataset[i] for i in range(n)]

    def detect_nested_columns(self) -> list[str]:
        """Identify columns with nested struct features that could be flattened.

        Returns:
            List of column names that contain nested struct types.
        """
        from datasets import features as feat_mod

        nested = []
        for name, feat_type in self.dataset.features.items():
            if isinstance(feat_type, dict) or (
                hasattr(feat_mod, "Sequence")
                and isinstance(feat_type, feat_mod.Sequence)
                and isinstance(feat_type.feature, dict)
            ):
                nested.append(name)
        return nested

    def detect_special_features(self) -> dict[str, str]:
        """Identify columns with special feature types (Image, Audio, ClassLabel).

        Returns:
            Dictionary mapping column names to their special feature type name.
        """
        from datasets.features import Audio, ClassLabel, Image

        special_types = (Image, Audio, ClassLabel)
        result: dict[str, str] = {}
        for name, feat_type in self.dataset.features.items():
            if isinstance(feat_type, special_types):
                result[name] = type(feat_type).__name__
        return result

    def print_summary(self, num_samples: int = 3) -> None:
        """Print a formatted summary of the dataset schema and sample data.

        Args:
            num_samples: Number of sample rows to display. Defaults to 3.
        """
        logger.info("=" * 60)
        logger.info("DATASET SCHEMA SUMMARY")
        logger.info("=" * 60)
        logger.info("Number of rows: %d", self.get_num_rows())
        logger.info("Number of columns: %d", len(self.get_column_names()))
        logger.info("")

        logger.info("Features:")
        for col_name, feat_type in self.get_features().items():
            logger.info("  %-30s %s", col_name, feat_type)

        special = self.detect_special_features()
        if special:
            logger.info("")
            logger.info("Special feature types:")
            for col_name, type_name in special.items():
                logger.info("  %-30s %s", col_name, type_name)

        nested = self.detect_nested_columns()
        if nested:
            logger.info("")
            logger.info("Nested columns (candidates for flattening): %s", nested)

        samples = self.get_sample(num_samples)
        if samples:
            logger.info("")
            logger.info("Sample rows:")
            for i, sample in enumerate(samples):
                # Truncate long values for readability
                truncated = {}
                for k, v in sample.items():
                    s = repr(v)
                    truncated[k] = s[:80] + "..." if len(s) > 80 else s
                logger.info("  [%d] %s", i, truncated)

        logger.info("=" * 60)
