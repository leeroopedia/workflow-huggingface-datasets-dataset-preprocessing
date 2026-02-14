"""End-to-end preprocessing pipeline orchestrator.

Runs all six preprocessing steps in sequence based on a YAML configuration,
providing a single entry point for the full preprocessing workflow.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Union

from datasets import Dataset, DatasetDict

from src.preprocessing.column_transforms import ColumnTransformer
from src.preprocessing.filter_transform import FilterTransform
from src.preprocessing.format_setter import FormatSetter
from src.preprocessing.map_transform import MapTransform
from src.preprocessing.schema_inspector import SchemaInspector
from src.preprocessing.split_shuffle_select import SplitShuffleSelect

logger = logging.getLogger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for the preprocessing pipeline.

    Attributes:
        rename_columns: Mapping of old column names to new names.
        remove_columns: List of column names to remove.
        flatten: Whether to flatten nested struct columns.
        map_function: Callable for the map step. None to skip.
        map_batched: Whether the map function operates on batches.
        map_batch_size: Batch size for the map step.
        map_remove_columns: Columns to remove during the map step.
        filter_function: Callable predicate for filtering. None to skip.
        filter_batched: Whether the filter function operates on batches.
        test_size: Test split size (fraction or count). None to skip splitting.
        shuffle: Whether to shuffle the dataset.
        shuffle_seed: Random seed for shuffling.
        stratify_by_column: Column name for stratified splitting.
        sort_by: Column(s) to sort by. None to skip sorting.
        sort_reverse: Sort direction(s).
        output_format: Output format type (torch, numpy, etc.). None to skip.
        output_columns: Columns to include in the formatted output.
        num_proc: Number of processes for parallel operations.
    """

    rename_columns: dict[str, str] = field(default_factory=dict)
    remove_columns: list[str] = field(default_factory=list)
    flatten: bool = False
    map_function: Optional[Callable] = None
    map_batched: bool = False
    map_batch_size: int = 1000
    map_remove_columns: Optional[list[str]] = None
    filter_function: Optional[Callable] = None
    filter_batched: bool = False
    test_size: Optional[Union[float, int]] = None
    shuffle: bool = True
    shuffle_seed: Optional[int] = 42
    stratify_by_column: Optional[str] = None
    sort_by: Optional[Union[str, list[str]]] = None
    sort_reverse: Union[bool, list[bool]] = False
    output_format: Optional[str] = None
    output_columns: Optional[list[str]] = None
    num_proc: Optional[int] = None


def run_pipeline(
    dataset: Dataset,
    config: PipelineConfig,
) -> Union[Dataset, DatasetDict]:
    """Run the full preprocessing pipeline on a dataset.

    Executes all six steps in order:
    1. Inspect raw schema
    2. Apply column transformations
    3. Apply map function
    4. Filter the dataset
    5. Split, shuffle, and select
    6. Set output format

    Steps are skipped when their configuration is empty/None.

    Args:
        dataset: Input HuggingFace Dataset.
        config: Pipeline configuration.

    Returns:
        Processed Dataset or DatasetDict (if train_test_split was applied).
    """
    logger.info("Starting preprocessing pipeline")

    # Step 1: Inspect raw schema
    logger.info("Step 1/6: Inspecting raw schema")
    inspector = SchemaInspector(dataset)
    inspector.print_summary()

    # Step 2: Apply column transformations
    logger.info("Step 2/6: Applying column transformations")
    ct = ColumnTransformer(dataset)
    if config.flatten:
        dataset = ct.flatten()
    if config.rename_columns:
        dataset = ct.rename_columns(config.rename_columns)
    if config.remove_columns:
        dataset = ct.remove_columns(config.remove_columns)

    # Step 3: Apply map function
    if config.map_function is not None:
        logger.info("Step 3/6: Applying map function")
        mt = MapTransform(dataset)
        dataset = mt.apply(
            function=config.map_function,
            batched=config.map_batched,
            batch_size=config.map_batch_size,
            remove_columns=config.map_remove_columns,
            num_proc=config.num_proc,
        )
    else:
        logger.info("Step 3/6: Skipping map (no function provided)")

    # Step 4: Filter the dataset
    if config.filter_function is not None:
        logger.info("Step 4/6: Filtering dataset")
        ft = FilterTransform(dataset)
        dataset = ft.apply(
            function=config.filter_function,
            batched=config.filter_batched,
            num_proc=config.num_proc,
        )
    else:
        logger.info("Step 4/6: Skipping filter (no function provided)")

    # Step 5: Split, shuffle, and select
    logger.info("Step 5/6: Split, shuffle, and select")
    sss = SplitShuffleSelect(dataset)

    if config.sort_by is not None:
        dataset = sss.sort(config.sort_by, reverse=config.sort_reverse)

    if config.shuffle:
        dataset = sss.shuffle(seed=config.shuffle_seed)

    result: Union[Dataset, DatasetDict]

    if config.test_size is not None:
        splits = sss.train_test_split(
            test_size=config.test_size,
            shuffle=False,  # Already shuffled above if requested
            stratify_by_column=config.stratify_by_column,
            seed=config.shuffle_seed,
        )
        result = splits
    else:
        result = dataset

    # Step 6: Set output format
    if config.output_format is not None:
        logger.info("Step 6/6: Setting output format to '%s'", config.output_format)
        if isinstance(result, DatasetDict):
            for split_name in result:
                result[split_name].set_format(
                    type=config.output_format,
                    columns=config.output_columns,
                )
        else:
            FormatSetter(result).set_format(
                format_type=config.output_format,
                columns=config.output_columns,
            )
    else:
        logger.info("Step 6/6: Skipping format setting (no format specified)")

    logger.info("Preprocessing pipeline complete")
    return result
