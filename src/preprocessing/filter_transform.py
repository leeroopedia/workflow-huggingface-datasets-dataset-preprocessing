"""Step 4: Filter the dataset.

Remove examples that do not meet quality criteria or relevance conditions.
The filter function evaluates a boolean predicate for each example and retains
only those that return True.
"""

import logging
from typing import Callable, Optional, Union

from datasets import Dataset

from src.utils.validation import validate_dataset

logger = logging.getLogger(__name__)


class FilterTransform:
    """Apply filter operations to a HuggingFace Dataset.

    Wraps Dataset.filter with logging and convenience methods for common
    filtering patterns.

    Example:
        >>> from datasets import load_dataset
        >>> ds = load_dataset("imdb", split="train[:100]")
        >>> ft = FilterTransform(ds)
        >>> ds = ft.apply(lambda x: len(x["text"]) > 100)
    """

    def __init__(self, dataset: Dataset) -> None:
        validate_dataset(dataset)
        self._dataset = dataset

    @property
    def dataset(self) -> Dataset:
        """Return the current dataset."""
        return self._dataset

    def apply(
        self,
        function: Callable,
        batched: bool = False,
        batch_size: int = 1000,
        with_indices: bool = False,
        input_columns: Optional[Union[str, list[str]]] = None,
        num_proc: Optional[int] = None,
        fn_kwargs: Optional[dict] = None,
        desc: Optional[str] = None,
    ) -> Dataset:
        """Filter examples using a boolean predicate function.

        Args:
            function: Predicate that returns True for examples to keep.
                For unbatched mode: ``function(example) -> bool``.
                For batched mode: ``function(batch) -> list[bool]``.
            batched: If True, process in batches.
            batch_size: Batch size when batched=True.
            with_indices: Pass row indices to the function.
            input_columns: Subset of columns to pass to the function.
            num_proc: Number of worker processes.
            fn_kwargs: Additional keyword arguments passed to the function.
            desc: Description for the progress bar.

        Returns:
            New Dataset containing only examples where the predicate is True.
        """
        before_count = self._dataset.num_rows
        desc = desc or "Filtering dataset"
        logger.info("%s (%d rows before filter)", desc, before_count)

        self._dataset = self._dataset.filter(
            function=function,
            with_indices=with_indices,
            input_columns=input_columns,
            batched=batched,
            batch_size=batch_size,
            fn_kwargs=fn_kwargs,
            num_proc=num_proc,
            desc=desc,
        )

        after_count = self._dataset.num_rows
        removed = before_count - after_count
        logger.info(
            "Filter complete: %d -> %d rows (removed %d, %.1f%%)",
            before_count,
            after_count,
            removed,
            (removed / before_count * 100) if before_count > 0 else 0,
        )
        return self._dataset

    def filter_by_length(
        self,
        column: str,
        min_length: Optional[int] = None,
        max_length: Optional[int] = None,
        num_proc: Optional[int] = None,
    ) -> Dataset:
        """Filter rows based on the length of values in a column.

        Args:
            column: Column name whose values' length to check.
            min_length: Minimum length (inclusive). None means no lower bound.
            max_length: Maximum length (inclusive). None means no upper bound.
            num_proc: Number of worker processes.

        Returns:
            Filtered Dataset.
        """

        def length_predicate(example: dict) -> bool:
            val = example[column]
            length = len(val) if val is not None else 0
            if min_length is not None and length < min_length:
                return False
            if max_length is not None and length > max_length:
                return False
            return True

        return self.apply(
            function=length_predicate,
            num_proc=num_proc,
            desc=f"Filtering by length of '{column}' (min={min_length}, max={max_length})",
        )

    def filter_by_value(
        self,
        column: str,
        allowed_values: list,
        num_proc: Optional[int] = None,
    ) -> Dataset:
        """Keep only rows where a column value is in the allowed set.

        Args:
            column: Column name to check.
            allowed_values: List of values to retain.
            num_proc: Number of worker processes.

        Returns:
            Filtered Dataset.
        """
        allowed_set = set(allowed_values)

        def value_predicate(example: dict) -> bool:
            return example[column] in allowed_set

        return self.apply(
            function=value_predicate,
            num_proc=num_proc,
            desc=f"Filtering '{column}' by allowed values",
        )
