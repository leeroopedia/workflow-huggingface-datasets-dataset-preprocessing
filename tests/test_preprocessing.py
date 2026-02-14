"""Tests for the dataset preprocessing pipeline modules.

Uses synthetic in-memory datasets to avoid network dependencies.
"""

import sys
from pathlib import Path

import pytest
from datasets import Dataset, Features, Value

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing.column_transforms import ColumnTransformer
from src.preprocessing.filter_transform import FilterTransform
from src.preprocessing.format_setter import FormatSetter
from src.preprocessing.map_transform import MapTransform
from src.preprocessing.schema_inspector import SchemaInspector
from src.preprocessing.split_shuffle_select import SplitShuffleSelect


@pytest.fixture
def sample_dataset() -> Dataset:
    """Create a small synthetic dataset for testing."""
    return Dataset.from_dict(
        {
            "text": ["hello world", "foo bar baz", "short", "another longer text here"],
            "label": [0, 1, 0, 1],
            "score": [0.5, 0.9, 0.1, 0.8],
        }
    )


class TestSchemaInspector:
    def test_get_features(self, sample_dataset: Dataset) -> None:
        inspector = SchemaInspector(sample_dataset)
        features = inspector.get_features()
        assert "text" in features
        assert "label" in features
        assert "score" in features

    def test_get_column_names(self, sample_dataset: Dataset) -> None:
        inspector = SchemaInspector(sample_dataset)
        assert inspector.get_column_names() == ["text", "label", "score"]

    def test_get_num_rows(self, sample_dataset: Dataset) -> None:
        inspector = SchemaInspector(sample_dataset)
        assert inspector.get_num_rows() == 4

    def test_get_sample(self, sample_dataset: Dataset) -> None:
        inspector = SchemaInspector(sample_dataset)
        samples = inspector.get_sample(n=2)
        assert len(samples) == 2
        assert "text" in samples[0]

    def test_invalid_input(self) -> None:
        with pytest.raises(TypeError):
            SchemaInspector("not a dataset")


class TestColumnTransformer:
    def test_rename_column(self, sample_dataset: Dataset) -> None:
        ct = ColumnTransformer(sample_dataset)
        result = ct.rename_column("text", "content")
        assert "content" in result.column_names
        assert "text" not in result.column_names

    def test_remove_columns(self, sample_dataset: Dataset) -> None:
        ct = ColumnTransformer(sample_dataset)
        result = ct.remove_columns(["score"])
        assert "score" not in result.column_names
        assert "text" in result.column_names

    def test_remove_nonexistent_column_raises(self, sample_dataset: Dataset) -> None:
        ct = ColumnTransformer(sample_dataset)
        with pytest.raises(ValueError, match="Columns not found"):
            ct.remove_columns(["nonexistent"])


class TestMapTransform:
    def test_apply_unbatched(self, sample_dataset: Dataset) -> None:
        mt = MapTransform(sample_dataset)
        result = mt.apply(
            function=lambda x: {"text_len": len(x["text"])},
        )
        assert "text_len" in result.column_names
        assert result[0]["text_len"] == len("hello world")

    def test_apply_batched(self, sample_dataset: Dataset) -> None:
        mt = MapTransform(sample_dataset)
        result = mt.apply(
            function=lambda batch: {
                "text_len": [len(t) for t in batch["text"]]
            },
            batched=True,
        )
        assert "text_len" in result.column_names
        assert result.num_rows == 4


class TestFilterTransform:
    def test_apply_filter(self, sample_dataset: Dataset) -> None:
        ft = FilterTransform(sample_dataset)
        result = ft.apply(function=lambda x: x["label"] == 1)
        assert result.num_rows == 2

    def test_filter_by_length(self, sample_dataset: Dataset) -> None:
        ft = FilterTransform(sample_dataset)
        result = ft.filter_by_length("text", min_length=6)
        # "short" has 5 chars, all others >= 6
        assert result.num_rows == 3

    def test_filter_by_value(self, sample_dataset: Dataset) -> None:
        ft = FilterTransform(sample_dataset)
        result = ft.filter_by_value("label", allowed_values=[0])
        assert result.num_rows == 2


class TestSplitShuffleSelect:
    def test_train_test_split(self, sample_dataset: Dataset) -> None:
        sss = SplitShuffleSelect(sample_dataset)
        splits = sss.train_test_split(test_size=0.5, seed=42)
        assert "train" in splits
        assert "test" in splits
        assert splits["train"].num_rows + splits["test"].num_rows == 4

    def test_shuffle(self, sample_dataset: Dataset) -> None:
        sss = SplitShuffleSelect(sample_dataset)
        result = sss.shuffle(seed=42)
        assert result.num_rows == 4

    def test_select(self, sample_dataset: Dataset) -> None:
        sss = SplitShuffleSelect(sample_dataset)
        result = sss.select([0, 2])
        assert result.num_rows == 2
        assert result[0]["text"] == "hello world"

    def test_sort(self, sample_dataset: Dataset) -> None:
        sss = SplitShuffleSelect(sample_dataset)
        result = sss.sort("score", reverse=True)
        assert result[0]["score"] == 0.9


class TestFormatSetter:
    def test_set_format_numpy(self, sample_dataset: Dataset) -> None:
        fs = FormatSetter(sample_dataset)
        result = fs.set_format(format_type="numpy", columns=["label"])
        assert result.format["type"] == "numpy"

    def test_with_format(self, sample_dataset: Dataset) -> None:
        fs = FormatSetter(sample_dataset)
        result = fs.with_format(format_type="numpy")
        assert result.format["type"] == "numpy"

    def test_reset_format(self, sample_dataset: Dataset) -> None:
        fs = FormatSetter(sample_dataset)
        fs.set_format(format_type="numpy")
        result = fs.reset_format()
        assert result.format["type"] is None
