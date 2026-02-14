"""Validation utilities for dataset preprocessing operations."""

from typing import Union

from datasets import Dataset


def validate_dataset(dataset: Dataset) -> None:
    """Validate that the input is a non-empty HuggingFace Dataset.

    Args:
        dataset: Object to validate.

    Raises:
        TypeError: If input is not a Dataset instance.
        ValueError: If dataset has zero rows.
    """
    if not isinstance(dataset, Dataset):
        raise TypeError(
            f"Expected a datasets.Dataset instance, got {type(dataset).__name__}"
        )
    if dataset.num_rows == 0:
        raise ValueError("Dataset is empty (0 rows)")


def validate_columns_exist(
    dataset: Dataset, columns: Union[str, list[str]]
) -> None:
    """Validate that specified columns exist in the dataset.

    Args:
        dataset: The dataset to check against.
        columns: Column name(s) to verify.

    Raises:
        ValueError: If any specified column does not exist in the dataset.
    """
    if isinstance(columns, str):
        columns = [columns]
    existing = set(dataset.column_names)
    missing = set(columns) - existing
    if missing:
        raise ValueError(
            f"Columns not found in dataset: {sorted(missing)}. "
            f"Available columns: {sorted(existing)}"
        )
