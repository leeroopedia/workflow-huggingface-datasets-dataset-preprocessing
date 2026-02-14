# HuggingFace Datasets: Dataset Preprocessing

> Transform, filter, and restructure loaded datasets to prepare them for ML model training using the HuggingFace `datasets` library.

## Overview

### What is this?

A structured preprocessing pipeline that takes a raw HuggingFace dataset and applies a sequence of transformations—column restructuring, mapping functions, filtering, splitting, and output formatting—to produce clean, model-ready data. It wraps the `datasets` library's built-in methods into organized, reusable modules.

### Why use this?

Preparing datasets for ML training involves repetitive steps: inspecting schemas, renaming columns, tokenizing text, filtering low-quality examples, creating train/test splits, and converting to framework-specific tensor formats. Without a structured pipeline, these steps tend to be scattered across notebooks and scripts, making them hard to reproduce, debug, or share. This workflow provides a consistent pattern for all of these operations.

### When to use this?

Use this workflow after loading a dataset (from the HuggingFace Hub or local files) and before feeding data to a model training loop.

**Example use cases:**
- Tokenizing text for NLP models (BERT, GPT, etc.)
- Resizing and normalizing images for vision models
- Filtering out low-quality or irrelevant examples
- Creating stratified train/test splits with class balance preservation
- Restructuring column schemas to match model input requirements
- Converting dataset output to PyTorch tensors, NumPy arrays, or TensorFlow tensors

---

## Quick Start

### Prerequisites

- Python 3.10+
- A HuggingFace dataset (from Hub or local)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-datasets-dataset-preprocessing.git
cd workflow-huggingface-datasets-dataset-preprocessing
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full pipeline with default settings (IMDB dataset, train/test split)
python scripts/run_pipeline.py --config config/default.yaml

# Inspect a dataset's schema before preprocessing
python scripts/inspect_dataset.py --dataset stanfordnlp/imdb --split train[:100]

# Run with CLI overrides
python scripts/run_pipeline.py --dataset stanfordnlp/imdb --split "train[:5000]" --test-size 0.2 --seed 42
```

---

## Project Structure

```
workflow-huggingface-datasets-dataset-preprocessing/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml                 # Default pipeline configuration
│   └── text_classification.yaml     # Config for text classification tasks
├── src/
│   ├── __init__.py
│   ├── pipeline.py                  # Pipeline orchestrator (runs all 6 steps)
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── schema_inspector.py      # Step 1: Inspect raw schema
│   │   ├── column_transforms.py     # Step 2: Rename, remove, cast, flatten
│   │   ├── map_transform.py         # Step 3: Apply map function
│   │   ├── filter_transform.py      # Step 4: Filter by predicate
│   │   ├── split_shuffle_select.py  # Step 5: Split, shuffle, sort, select
│   │   └── format_setter.py         # Step 6: Set output format
│   └── utils/
│       ├── __init__.py
│       ├── logging_config.py        # Logging setup
│       └── validation.py            # Input validation helpers
├── scripts/
│   ├── run_pipeline.py              # Main entry point (config or CLI)
│   └── inspect_dataset.py           # Standalone schema inspector
├── examples/
│   ├── text_classification_preprocessing.py  # Full NLP preprocessing example
│   └── custom_map_filter.py                  # Advanced map/filter patterns
└── tests/
    ├── __init__.py
    └── test_preprocessing.py        # Unit tests for all modules
```

**Why this structure?**

This is a data processing pipeline, so the code is organized by processing stage rather than by data type. Each step in the 6-step workflow has its own module in `src/preprocessing/`, making it straightforward to use steps independently or combine them through the pipeline orchestrator. Configuration is separated from code via YAML files, and scripts provide clear entry points.

---

## Configuration

The pipeline is configured via YAML files in the `config/` directory. You can also override any setting via CLI flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `dataset.name` | HuggingFace dataset name or local path | `stanfordnlp/imdb` |
| `dataset.split` | Split to load (supports slicing like `train[:1000]`) | `train[:1000]` |
| `columns.rename` | Column rename mapping (`{old: new}`) | `{}` |
| `columns.remove` | Columns to drop | `[]` |
| `columns.flatten` | Flatten nested struct columns | `false` |
| `map.enabled` | Enable the map transformation step | `false` |
| `map.batched` | Process in batches (faster for tokenization) | `true` |
| `map.batch_size` | Number of examples per batch | `1000` |
| `filter.enabled` | Enable the filter step | `false` |
| `filter.min_text_length` | Minimum text length to keep | `null` |
| `filter.max_text_length` | Maximum text length to keep | `null` |
| `split.test_size` | Test split fraction (0.0–1.0) or count | `0.2` |
| `split.shuffle` | Shuffle before splitting | `true` |
| `split.seed` | Random seed for reproducibility | `42` |
| `split.stratify_by` | Column for stratified splitting | `null` |
| `format.type` | Output format: `torch`, `numpy`, `tensorflow`, `jax`, etc. | `null` |
| `num_proc` | Number of parallel processes | `null` |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline follows six sequential steps. Each step can be used independently via its module or together through the orchestrator.

#### Step 1: Inspect Raw Schema

```python
from datasets import load_dataset
from src.preprocessing.schema_inspector import SchemaInspector

ds = load_dataset("stanfordnlp/imdb", split="train[:100]")
inspector = SchemaInspector(ds)
inspector.print_summary()
```

#### Step 2: Apply Column Transformations

```python
from src.preprocessing.column_transforms import ColumnTransformer

ct = ColumnTransformer(ds)
ds = ct.rename_column("text", "review")
ds = ct.remove_columns(["unnecessary_column"])
```

#### Step 3: Apply Map Function

```python
from src.preprocessing.map_transform import MapTransform

mt = MapTransform(ds)
# Single-example processing
ds = mt.apply(lambda x: {"word_count": len(x["review"].split())})

# Batched processing (faster)
ds = mt.apply(
    lambda batch: {"lengths": [len(t) for t in batch["review"]]},
    batched=True,
    num_proc=4,
)
```

#### Step 4: Filter the Dataset

```python
from src.preprocessing.filter_transform import FilterTransform

ft = FilterTransform(ds)
ds = ft.apply(lambda x: len(x["review"]) > 100)
# Or use convenience methods:
ds = ft.filter_by_length("review", min_length=100, max_length=5000)
ds = ft.filter_by_value("label", allowed_values=[0, 1])
```

#### Step 5: Split, Shuffle, and Select

```python
from src.preprocessing.split_shuffle_select import SplitShuffleSelect

sss = SplitShuffleSelect(ds)
splits = sss.train_test_split(test_size=0.2, seed=42, stratify_by_column="label")
# splits["train"], splits["test"]
```

#### Step 6: Set Output Format

```python
from src.preprocessing.format_setter import FormatSetter

fs = FormatSetter(splits["train"])
ds = fs.with_format("torch", columns=["input_ids", "attention_mask", "label"])
```

### Advanced: Using the Pipeline Orchestrator

```python
from datasets import load_dataset
from src.pipeline import PipelineConfig, run_pipeline

ds = load_dataset("stanfordnlp/imdb", split="train[:5000]")

config = PipelineConfig(
    rename_columns={"text": "review"},
    map_function=lambda x: {"text_length": len(x["review"])},
    filter_function=lambda x: x["text_length"] > 100,
    test_size=0.2,
    shuffle=True,
    shuffle_seed=42,
    stratify_by_column="label",
    output_format="numpy",
)

result = run_pipeline(ds, config)
# result is a DatasetDict with "train" and "test" splits
```

### CLI Options

```bash
python scripts/run_pipeline.py --help

# Key flags:
#   --config PATH        YAML config file
#   --dataset NAME       Override dataset name
#   --split SPLIT        Override split (e.g., "train[:1000]")
#   --test-size FLOAT    Override test split fraction
#   --seed INT           Override random seed
#   --output-format FMT  Override output format (torch, numpy, etc.)
#   --num-proc INT       Override parallelism
#   --log-level LEVEL    Set logging verbosity
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions with type hints on all function signatures.

---

## References

- [HuggingFace Datasets Documentation](https://huggingface.co/docs/datasets/)
- [Processing Data Guide](https://huggingface.co/docs/datasets/process)
- [HuggingFace Datasets GitHub Repository](https://github.com/huggingface/datasets)
- [Audio Processing Guide](https://huggingface.co/docs/datasets/audio_process)
- [Image Processing Guide](https://huggingface.co/docs/datasets/image_process)

---

## License

MIT
