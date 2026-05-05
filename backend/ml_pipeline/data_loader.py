"""
Data loader and dataset preparation for LoRA fine-tuning.
"""
import pandas as pd
from datasets import Dataset, DatasetDict
from typing import Tuple

def load_data(train_csv_path: str, test_csv_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load train and test dataframes."""
    train_df = pd.read_csv(train_csv_path)
    test_df = pd.read_csv(test_csv_path)
    return train_df, test_df

def prepare_hf_dataset(df: pd.DataFrame, split_ratio: float = 0.9) -> DatasetDict:
    """
    Convert a Pandas DataFrame to a Hugging Face DatasetDict
    with train and validation splits.
    """
    dataset = Dataset.from_pandas(df)
    
    # Split into train/val
    train_test_split = dataset.train_test_split(test_size=1.0 - split_ratio, seed=42)
    return DatasetDict({
        "train": train_test_split["train"],
        "validation": train_test_split["test"]
    })
