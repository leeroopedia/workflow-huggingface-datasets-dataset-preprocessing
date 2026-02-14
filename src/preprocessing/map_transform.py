"""Step 3: Apply the map function for row-level transformations.

Transform each example (or batch of examples) using a user-defined function via
the Dataset.map method. This is the primary tool for tokenization, feature
extraction, augmentation, and derived column creation.
"""

import logging
from typing import Callable, Optional, Union

from datasets import Dataset, Features

from src.utils.validation import validate_dataset

logger = logging.getLogger(__name__)


class MapTransform:
    """Apply map-based transformations to a HuggingFace Dataset.

    Wraps Dataset.map with sensible defaults, input validation, and logging.
    Supports both single-example and batched processing with optional
    multiprocessing.

    Example:
        >>> from datasets import load_dataset
        >>> ds = load_dataset("imdb", split="train[:100]")
        >>> mt = MapTransform(ds)
        >>> ds = mt.apply(lambda x: {"text_len": len(x["text"])})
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
        with_rank: bool = False,
        input_columns: Optional[Union[str, list[str]]] = None,
        remove_columns: Optional[Union[str, list[str]]] = None,
        num_proc: Optional[int] = None,
        fn_kwargs: Optional[dict] = None,
        features: Optional[Features] = None,
        desc: Optional[str] = None,
    ) -> Dataset:
        """Apply a transformation function to all examples in the dataset.

        Args:
            function: Transformation function. For unbatched mode, receives a dict
                and returns a dict. For batched mode, receives a dict of lists and
                returns a dict of lists.
            batched: If True, process examples in batches. Significantly faster
                for operations like tokenization.
            batch_size: Number of examples per batch when batched=True.
            with_indices: Pass row indices to the function as a second argument.
            with_rank: Pass process rank to the function (useful with num_proc).
            input_columns: Subset of columns to pass to the function.
            remove_columns: Columns to drop from the result.
            num_proc: Number of worker processes for parallel execution.
            fn_kwargs: Additional keyword arguments passed to the function.
            features: Explicit output Features schema.
            desc: Description displayed in the progress bar.

        Returns:
            New Dataset with the transformation applied.
        """
        desc = desc or "Applying map transform"
        logger.info(
            "%s (batched=%s, batch_size=%d, num_proc=%s)",
            desc,
            batched,
            batch_size,
            num_proc,
        )

        self._dataset = self._dataset.map(
            function=function,
            with_indices=with_indices,
            with_rank=with_rank,
            input_columns=input_columns,
            batched=batched,
            batch_size=batch_size,
            remove_columns=remove_columns,
            fn_kwargs=fn_kwargs,
            num_proc=num_proc,
            features=features,
            desc=desc,
        )

        logger.info(
            "Map transform complete. Result: %d rows, %d columns",
            self._dataset.num_rows,
            len(self._dataset.column_names),
        )
        return self._dataset

    def apply_tokenizer(
        self,
        tokenizer: Callable,
        text_column: str = "text",
        remove_original: bool = True,
        max_length: Optional[int] = None,
        padding: Union[bool, str] = "max_length",
        truncation: bool = True,
        num_proc: Optional[int] = None,
    ) -> Dataset:
        """Convenience method to apply a HuggingFace tokenizer to a text column.

        Args:
            tokenizer: A HuggingFace tokenizer (or any callable with the same
                interface).
            text_column: Name of the column containing text to tokenize.
            remove_original: Whether to remove the original text column.
            max_length: Maximum sequence length for tokenization.
            padding: Padding strategy ("max_length", True, False).
            truncation: Whether to truncate sequences exceeding max_length.
            num_proc: Number of worker processes.

        Returns:
            New Dataset with tokenized columns (input_ids, attention_mask, etc.).
        """
        tokenizer_kwargs = {
            "padding": padding,
            "truncation": truncation,
        }
        if max_length is not None:
            tokenizer_kwargs["max_length"] = max_length

        def tokenize_fn(examples: dict) -> dict:
            return tokenizer(examples[text_column], **tokenizer_kwargs)

        remove_cols = [text_column] if remove_original else None

        return self.apply(
            function=tokenize_fn,
            batched=True,
            remove_columns=remove_cols,
            num_proc=num_proc,
            desc=f"Tokenizing '{text_column}'",
        )
