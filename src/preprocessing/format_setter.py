"""Step 6: Set the output format for ML framework integration.

Configure the dataset to return examples in the format expected by your ML
framework (PyTorch, TensorFlow, NumPy, JAX). The format setting controls how
data is converted when accessed via indexing or iteration.
"""

import logging
from typing import Optional

from datasets import Dataset

from src.utils.validation import validate_dataset

logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = [
    None,
    "torch",
    "tensorflow",
    "numpy",
    "jax",
    "pandas",
    "polars",
    "arrow",
]


class FormatSetter:
    """Set output format for ML framework compatibility.

    Example:
        >>> from datasets import load_dataset
        >>> ds = load_dataset("imdb", split="train[:100]")
        >>> fs = FormatSetter(ds)
        >>> ds = fs.with_format("torch", columns=["input_ids", "label"])
    """

    def __init__(self, dataset: Dataset) -> None:
        validate_dataset(dataset)
        self._dataset = dataset

    @property
    def dataset(self) -> Dataset:
        """Return the current dataset."""
        return self._dataset

    def set_format(
        self,
        format_type: Optional[str] = None,
        columns: Optional[list[str]] = None,
        output_all_columns: bool = False,
    ) -> Dataset:
        """Set the output format in-place.

        Modifies the dataset so that ``__getitem__`` returns data in the
        specified format. This is an in-place operation.

        Args:
            format_type: One of None, "torch", "tensorflow", "numpy", "jax",
                "pandas", "polars", "arrow".
            columns: Columns to format. None means all columns.
            output_all_columns: If True, keep unformatted columns as Python
                objects alongside formatted ones.

        Returns:
            The dataset (modified in-place).
        """
        logger.info(
            "Setting format: type=%s, columns=%s", format_type, columns
        )
        self._dataset.set_format(
            type=format_type,
            columns=columns,
            output_all_columns=output_all_columns,
        )
        return self._dataset

    def with_format(
        self,
        format_type: Optional[str] = None,
        columns: Optional[list[str]] = None,
        output_all_columns: bool = False,
    ) -> Dataset:
        """Return a new dataset with the specified output format.

        Unlike ``set_format``, this returns a new Dataset copy instead of
        modifying in-place.

        Args:
            format_type: One of None, "torch", "tensorflow", "numpy", "jax",
                "pandas", "polars", "arrow".
            columns: Columns to format. None means all columns.
            output_all_columns: If True, keep unformatted columns as Python
                objects alongside formatted ones.

        Returns:
            New Dataset with the format applied.
        """
        logger.info(
            "Creating formatted copy: type=%s, columns=%s",
            format_type,
            columns,
        )
        self._dataset = self._dataset.with_format(
            type=format_type,
            columns=columns,
            output_all_columns=output_all_columns,
        )
        return self._dataset

    def reset_format(self) -> Dataset:
        """Reset the format to the default (Python dicts).

        Returns:
            The dataset with format reset to None.
        """
        logger.info("Resetting format to default (Python dicts)")
        self._dataset.reset_format()
        return self._dataset
