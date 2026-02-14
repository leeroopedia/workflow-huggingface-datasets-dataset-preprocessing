"""Step 5: Split, shuffle, and select subsets.

Prepare the dataset for training by splitting into train/test subsets,
shuffling to randomize example order, sorting by column values, and selecting
specific row subsets.
"""

import logging
from typing import Optional, Sequence, Union

from datasets import Dataset, DatasetDict

from src.utils.validation import validate_dataset

logger = logging.getLogger(__name__)


class SplitShuffleSelect:
    """Split, shuffle, sort, and select operations for a HuggingFace Dataset.

    Example:
        >>> from datasets import load_dataset
        >>> ds = load_dataset("imdb", split="train[:1000]")
        >>> sss = SplitShuffleSelect(ds)
        >>> splits = sss.train_test_split(test_size=0.2, seed=42)
    """

    def __init__(self, dataset: Dataset) -> None:
        validate_dataset(dataset)
        self._dataset = dataset

    @property
    def dataset(self) -> Dataset:
        """Return the current dataset."""
        return self._dataset

    def train_test_split(
        self,
        test_size: Optional[Union[float, int]] = None,
        train_size: Optional[Union[float, int]] = None,
        shuffle: bool = True,
        stratify_by_column: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> DatasetDict:
        """Split the dataset into train and test subsets.

        Args:
            test_size: Fraction (0.0-1.0) or absolute number of test examples.
            train_size: Fraction or absolute number of train examples.
            shuffle: Whether to shuffle before splitting.
            stratify_by_column: Column name for stratified splitting to preserve
                label distribution across splits.
            seed: Random seed for reproducibility.

        Returns:
            DatasetDict with "train" and "test" keys.
        """
        logger.info(
            "Splitting dataset (test_size=%s, shuffle=%s, stratify=%s, seed=%s)",
            test_size,
            shuffle,
            stratify_by_column,
            seed,
        )
        splits = self._dataset.train_test_split(
            test_size=test_size,
            train_size=train_size,
            shuffle=shuffle,
            stratify_by_column=stratify_by_column,
            seed=seed,
        )
        logger.info(
            "Split complete: train=%d rows, test=%d rows",
            splits["train"].num_rows,
            splits["test"].num_rows,
        )
        return splits

    def shuffle(self, seed: Optional[int] = None) -> Dataset:
        """Shuffle the dataset into a random order.

        Args:
            seed: Random seed for reproducibility.

        Returns:
            New Dataset with shuffled row order.
        """
        logger.info("Shuffling dataset (seed=%s)", seed)
        self._dataset = self._dataset.shuffle(seed=seed)
        return self._dataset

    def select(self, indices: Union[list[int], range]) -> Dataset:
        """Select specific rows by index.

        Args:
            indices: Row indices to select.

        Returns:
            New Dataset containing only the selected rows.
        """
        logger.info("Selecting %d rows by index", len(indices))
        self._dataset = self._dataset.select(indices)
        return self._dataset

    def sort(
        self,
        column_names: Union[str, Sequence[str]],
        reverse: Union[bool, Sequence[bool]] = False,
    ) -> Dataset:
        """Sort the dataset by one or more columns.

        Args:
            column_names: Column(s) to sort by.
            reverse: If True, sort in descending order. Can be a list matching
                column_names for per-column sort direction.

        Returns:
            New Dataset sorted by the specified columns.
        """
        logger.info("Sorting by %s (reverse=%s)", column_names, reverse)
        self._dataset = self._dataset.sort(
            column_names=column_names, reverse=reverse
        )
        return self._dataset
