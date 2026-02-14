"""Step 2: Apply column-level transformations.

Restructure the dataset schema by renaming, removing, casting, and flattening
columns to match model input expectations.
"""

import logging
from typing import Optional, Union

from datasets import Dataset, Features

from src.utils.validation import validate_columns_exist, validate_dataset

logger = logging.getLogger(__name__)


class ColumnTransformer:
    """Apply column-level transformations to a HuggingFace Dataset.

    Wraps rename_column, remove_columns, cast, and flatten operations with
    input validation and logging.

    Example:
        >>> from datasets import load_dataset
        >>> ds = load_dataset("imdb", split="train[:100]")
        >>> ct = ColumnTransformer(ds)
        >>> ds = ct.rename_column("text", "review_text")
        >>> ds = ct.remove_columns(["label"])
    """

    def __init__(self, dataset: Dataset) -> None:
        validate_dataset(dataset)
        self._dataset = dataset

    @property
    def dataset(self) -> Dataset:
        """Return the current dataset."""
        return self._dataset

    def rename_column(
        self, original_name: str, new_name: str
    ) -> Dataset:
        """Rename a single column.

        Args:
            original_name: Current column name.
            new_name: Desired new column name.

        Returns:
            New Dataset with the column renamed.
        """
        validate_columns_exist(self._dataset, original_name)
        logger.info("Renaming column '%s' -> '%s'", original_name, new_name)
        self._dataset = self._dataset.rename_column(original_name, new_name)
        return self._dataset

    def rename_columns(self, column_mapping: dict[str, str]) -> Dataset:
        """Rename multiple columns at once.

        Args:
            column_mapping: Dictionary mapping original names to new names.

        Returns:
            New Dataset with all specified columns renamed.
        """
        validate_columns_exist(self._dataset, list(column_mapping.keys()))
        logger.info("Renaming columns: %s", column_mapping)
        self._dataset = self._dataset.rename_columns(column_mapping)
        return self._dataset

    def remove_columns(
        self, column_names: Union[str, list[str]]
    ) -> Dataset:
        """Remove one or more columns from the dataset.

        Args:
            column_names: Column name(s) to remove.

        Returns:
            New Dataset without the specified columns.
        """
        if isinstance(column_names, str):
            column_names = [column_names]
        validate_columns_exist(self._dataset, column_names)
        logger.info("Removing columns: %s", column_names)
        self._dataset = self._dataset.remove_columns(column_names)
        return self._dataset

    def cast(
        self,
        features: Features,
        num_proc: Optional[int] = None,
    ) -> Dataset:
        """Cast columns to new types according to the provided Features schema.

        Args:
            features: Target Features schema to cast to.
            num_proc: Number of processes for parallel casting.

        Returns:
            New Dataset with columns cast to the specified types.
        """
        logger.info("Casting dataset to new schema: %s", features)
        self._dataset = self._dataset.cast(features, num_proc=num_proc)
        return self._dataset

    def flatten(self, max_depth: int = 16) -> Dataset:
        """Flatten nested struct columns into top-level columns.

        Nested columns are expanded with dot-separated names
        (e.g., ``metadata.author`` becomes a top-level column).

        Args:
            max_depth: Maximum nesting depth to flatten. Defaults to 16.

        Returns:
            New Dataset with nested columns flattened.
        """
        logger.info("Flattening nested columns (max_depth=%d)", max_depth)
        self._dataset = self._dataset.flatten(max_depth=max_depth)
        return self._dataset
