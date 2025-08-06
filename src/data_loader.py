"""
Data Loader Module

This module provides abstract and concrete implementations for loading text datasets
from various sources. The design is modular to support different input formats.
"""

import csv
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class TextDataset:
    """
    Container for text dataset with labels and metadata.

    Attributes:
        texts: List of text samples
        labels: List of corresponding labels
        metadata: Optional dictionary containing additional information
    """

    texts: List[str]
    labels: List[str]
    metadata: Optional[Dict[str, Any]] = None

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Tuple[str, str]:
        return self.texts[idx], self.labels[idx]

    def get_unique_labels(self) -> List[str]:
        """Return unique labels in the dataset."""
        return list(set(self.labels))

    def get_label_distribution(self) -> Dict[str, int]:
        """Return label distribution as dictionary."""
        distribution = {}
        for label in self.labels:
            distribution[label] = distribution.get(label, 0) + 1
        return distribution

    def filter_by_label(self, target_labels: List[str]) -> "TextDataset":
        """Filter dataset to only include specified labels."""
        filtered_texts = []
        filtered_labels = []

        for text, label in zip(self.texts, self.labels):
            if label in target_labels:
                filtered_texts.append(text)
                filtered_labels.append(label)

        return TextDataset(
            texts=filtered_texts, labels=filtered_labels, metadata=self.metadata
        )

    def validate(self) -> List[str]:
        """
        Validate dataset consistency and return list of issues found.

        Returns:
            List of validation error messages
        """
        issues = []

        if len(self.texts) != len(self.labels):
            issues.append(
                f"Mismatch between texts ({len(self.texts)}) and labels ({len(self.labels)}) count"
            )

        empty_texts = sum(1 for text in self.texts if not text.strip())
        if empty_texts > 0:
            issues.append(f"Found {empty_texts} empty or whitespace-only texts")

        empty_labels = sum(1 for label in self.labels if not label.strip())
        if empty_labels > 0:
            issues.append(f"Found {empty_labels} empty or whitespace-only labels")

        return issues


class BaseDataLoader(ABC):
    """
    Abstract base class for data loaders.

    This provides a common interface for loading text datasets from different sources.
    """

    @abstractmethod
    def load(self, source: str, **kwargs) -> TextDataset:
        """
        Load dataset from source.

        Args:
            source: Path or identifier for the data source
            **kwargs: Additional parameters specific to the loader

        Returns:
            TextDataset object containing the loaded data
        """
        pass

    @abstractmethod
    def validate_source(self, source: str) -> bool:
        """
        Validate if the source can be loaded by this loader.

        Args:
            source: Path or identifier for the data source

        Returns:
            True if source is valid for this loader
        """
        pass


class CSVDataLoader(BaseDataLoader):
    """
    Data loader for CSV files with text and label columns.

    Expects CSV format with configurable separator and column names.
    """

    def __init__(
        self,
        separator: str = ";",
        text_column: str = "text",
        label_column: str = "label",
        encoding: str = "utf-8",
        skip_header: bool = False,
    ):
        """
        Initialize CSV data loader.

        Args:
            separator: CSV field separator
            text_column: Name or index of text column
            label_column: Name or index of label column
            encoding: File encoding
            skip_header: Whether to skip the first row as header
        """
        self.separator = separator
        self.text_column = text_column
        self.label_column = label_column
        self.encoding = encoding
        self.skip_header = skip_header

    def validate_source(self, source: str) -> bool:
        """Validate if the CSV file exists and is readable."""
        try:
            path = Path(source)
            return path.exists() and path.is_file() and path.suffix.lower() == ".csv"
        except Exception as e:
            logger.error(f"Error validating CSV source {source}: {e}")
            return False

    def load(self, source: str, **kwargs) -> TextDataset:
        """
        Load dataset from CSV file.

        Args:
            source: Path to CSV file
            **kwargs: Additional parameters (max_rows, etc.)

        Returns:
            TextDataset object

        Raises:
            FileNotFoundError: If CSV file doesn't exist
            ValueError: If required columns are missing or data is invalid
        """
        if not self.validate_source(source):
            raise FileNotFoundError(f"CSV file not found or invalid: {source}")

        max_rows = kwargs.get("max_rows", None)

        try:
            # Try to determine if we're using column names or indices
            if isinstance(self.text_column, str) and isinstance(self.label_column, str):
                return self._load_with_headers(source, max_rows)
            else:
                return self._load_with_indices(source, max_rows)

        except Exception as e:
            logger.error(f"Error loading CSV file {source}: {e}")
            raise ValueError(f"Failed to load CSV file: {e}")

    def _load_with_headers(self, source: str, max_rows: Optional[int]) -> TextDataset:
        """Load CSV using column headers."""
        df = pd.read_csv(
            source, sep=self.separator, encoding=self.encoding, nrows=max_rows
        )

        if self.text_column not in df.columns:
            raise ValueError(
                f"Text column '{self.text_column}' not found in CSV. Available columns: {list(df.columns)}"
            )

        if self.label_column not in df.columns:
            raise ValueError(
                f"Label column '{self.label_column}' not found in CSV. Available columns: {list(df.columns)}"
            )

        # Handle missing values
        df = df.dropna(subset=[self.text_column, self.label_column])

        texts = df[self.text_column].astype(str).tolist()
        labels = df[self.label_column].astype(str).tolist()

        metadata = {
            "source": source,
            "total_rows": len(df),
            "columns": list(df.columns),
            "separator": self.separator,
        }

        return TextDataset(texts=texts, labels=labels, metadata=metadata)

    def _load_with_indices(self, source: str, max_rows: Optional[int]) -> TextDataset:
        """Load CSV using column indices."""
        texts = []
        labels = []

        with open(source, "r", encoding=self.encoding) as file:
            reader = csv.reader(file, delimiter=self.separator)

            if self.skip_header:
                next(reader, None)

            for row_idx, row in enumerate(reader):
                if max_rows is not None and row_idx >= max_rows:
                    break

                if len(row) <= max(self.text_column, self.label_column): # type: ignore
                    logger.warning(
                        f"Row {row_idx} has insufficient columns: {len(row)}"
                    )
                    continue

                try:
                    text = row[self.text_column].strip() # type: ignore
                    label = row[self.label_column].strip() # type: ignore

                    if text and label:  # Skip empty entries
                        texts.append(text)
                        labels.append(label)
                except IndexError:
                    logger.warning(f"Skipping row {row_idx} due to index error")
                    continue

        metadata = {
            "source": source,
            "total_rows": len(texts),
            "text_column_index": self.text_column,
            "label_column_index": self.label_column,
            "separator": self.separator,
        }

        return TextDataset(texts=texts, labels=labels, metadata=metadata)


class DataLoader:
    """
    Factory class for creating appropriate data loaders based on source type.
    """

    _loaders = {"csv": CSVDataLoader}

    @classmethod
    def create_loader(cls, loader_type: str, **kwargs) -> BaseDataLoader:
        """
        Create a data loader instance.

        Args:
            loader_type: Type of loader ('csv', etc.)
            **kwargs: Parameters to pass to the loader constructor

        Returns:
            Configured data loader instance

        Raises:
            ValueError: If loader_type is not supported
        """
        if loader_type.lower() not in cls._loaders:
            available_types = list(cls._loaders.keys())
            raise ValueError(
                f"Unsupported loader type '{loader_type}'. Available types: {available_types}"
            )

        loader_class = cls._loaders[loader_type.lower()]
        return loader_class(**kwargs)

    @classmethod
    def load_csv(
        cls,
        file_path: str,
        separator: str = ";",
        text_column: str = "text",
        label_column: str = "label",
        encoding: str = "utf-8",
        max_rows: Optional[int] = None,
    ) -> TextDataset:
        """
        Convenience method to load CSV files directly.

        Args:
            file_path: Path to CSV file
            separator: Field separator
            text_column: Name or index of text column
            label_column: Name or index of label column
            encoding: File encoding
            max_rows: Maximum number of rows to load

        Returns:
            TextDataset object
        """
        loader = cls.create_loader(
            "csv",
            separator=separator,
            text_column=text_column,
            label_column=label_column,
            encoding=encoding,
        )

        return loader.load(file_path, max_rows=max_rows)

    @classmethod
    def register_loader(cls, name: str, loader_class: type):
        """
        Register a new data loader class.

        Args:
            name: Name to register the loader under
            loader_class: Class that implements BaseDataLoader
        """
        if not issubclass(loader_class, BaseDataLoader):
            raise ValueError("Loader class must inherit from BaseDataLoader")

        cls._loaders[name.lower()] = loader_class # type: ignore
        logger.info(f"Registered new data loader: {name}")
