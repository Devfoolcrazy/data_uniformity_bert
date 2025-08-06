"""
Embedder Module

This module provides text embedding functionality using various transformer models,
with a focus on CamemBERTav2 for French text processing.
"""

import logging
import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from .data_loader import TextDataset

logger = logging.getLogger(__name__)


class TextEmbeddingDataset(Dataset):
    """PyTorch Dataset for batch processing of text embeddings."""

    def __init__(self, texts: List[str], tokenizer, max_length: int = 512):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text = self.texts[idx]

        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].flatten(),
            "attention_mask": encoding["attention_mask"].flatten(),
            "text_idx": torch.tensor(idx, dtype=torch.long),
        }


class BaseEmbedder(ABC):
    """Abstract base class for text embedders."""

    @abstractmethod
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Embed a list of texts into vector representations.

        Args:
            texts: List of text strings to embed

        Returns:
            Numpy array of shape (n_texts, embedding_dim)
        """
        pass

    @abstractmethod
    def get_embedding_dimension(self) -> int:
        """Return the dimension of the embedding vectors."""
        pass


class TransformerEmbedder(BaseEmbedder):
    """
    Embedder implementation using Hugging Face Transformer models.

    Optimized for CamemBERTav2 but supports any transformer model.
    """

    def __init__(
        self,
        model_name: str = "almanach/camembertav2-base",
        max_length: int = 512,
        batch_size: int = 32,
        device: Optional[str] = None,
        pooling_strategy: str = "cls",
        normalize_embeddings: bool = True,
        cache_dir: Optional[str] = None,
    ):
        """
        Initialize transformer embedder.

        Args:
            model_name: Name of the transformer model to use
            max_length: Maximum sequence length for tokenization
            batch_size: Batch size for processing
            device: Device to use ('cuda', 'cpu', or None for auto-detection)
            pooling_strategy: How to pool token embeddings ('cls', 'mean', 'max')
            normalize_embeddings: Whether to normalize embeddings to unit length
            cache_dir: Directory to cache model files
        """
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.pooling_strategy = pooling_strategy
        self.normalize_embeddings = normalize_embeddings
        self.cache_dir = cache_dir

        # Auto-detect device if not specified
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logger.info(f"Initializing embedder with model: {model_name}")
        logger.info(f"Using device: {self.device}")

        # Load model and tokenizer
        self._load_model()

    def _load_model(self):
        """Load the transformer model and tokenizer."""
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, cache_dir=self.cache_dir
            )
            self.model = AutoModel.from_pretrained(
                self.model_name, cache_dir=self.cache_dir
            )
            self.model.to(self.device)
            self.model.eval()

            logger.info(f"Successfully loaded model: {self.model_name}")

        except Exception as e:
            logger.error(f"Failed to load model {self.model_name}: {e}")
            raise

    def get_embedding_dimension(self) -> int:
        """Return the dimension of the embedding vectors."""
        return self.model.config.hidden_size

    def _pool_embeddings(
        self, token_embeddings: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Pool token embeddings into sentence embeddings.

        Args:
            token_embeddings: Token embeddings [batch_size, seq_len, hidden_size]
            attention_mask: Attention mask [batch_size, seq_len]

        Returns:
            Sentence embeddings [batch_size, hidden_size]
        """
        if self.pooling_strategy == "cls":
            # Use [CLS] token embedding
            return token_embeddings[:, 0, :]

        elif self.pooling_strategy == "mean":
            # Mean pooling with attention mask
            input_mask_expanded = (
                attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            )
            sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            return sum_embeddings / sum_mask

        elif self.pooling_strategy == "max":
            # Max pooling with attention mask
            input_mask_expanded = (
                attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
            )
            token_embeddings[
                input_mask_expanded == 0
            ] = -1e9  # Set padding tokens to large negative value
            return torch.max(token_embeddings, 1)[0]

        else:
            raise ValueError(f"Unknown pooling strategy: {self.pooling_strategy}")

    def embed_texts(self, texts: List[str], show_progress: bool = True) -> np.ndarray:
        """
        Embed a list of texts into vector representations.

        Args:
            texts: List of text strings to embed
            show_progress: Whether to show progress bar

        Returns:
            Numpy array of shape (n_texts, embedding_dim)
        """
        if not texts:
            return np.array([])

        logger.info(f"Embedding {len(texts)} texts using {self.model_name}")

        # Create dataset and dataloader
        dataset = TextEmbeddingDataset(texts, self.tokenizer, self.max_length)
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,  # Set to 0 to avoid multiprocessing issues
        )

        embeddings = []

        with torch.no_grad():
            progress_bar = (
                tqdm(dataloader, desc="Embedding texts")
                if show_progress
                else dataloader
            )

            for batch in progress_bar:
                # Move batch to device
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)

                # Get model outputs
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)

                # Pool token embeddings to sentence embeddings
                sentence_embeddings = self._pool_embeddings(
                    outputs.last_hidden_state, attention_mask
                )

                # Normalize embeddings if requested
                if self.normalize_embeddings:
                    sentence_embeddings = torch.nn.functional.normalize(
                        sentence_embeddings, p=2, dim=1
                    )

                # Move to CPU and convert to numpy
                embeddings.append(sentence_embeddings.cpu().numpy())

        # Concatenate all embeddings
        all_embeddings = np.vstack(embeddings)

        logger.info(f"Generated embeddings with shape: {all_embeddings.shape}")
        return all_embeddings

    def embed_dataset(
        self, dataset: TextDataset, show_progress: bool = True
    ) -> np.ndarray:
        """
        Embed texts from a TextDataset.

        Args:
            dataset: TextDataset containing texts to embed
            show_progress: Whether to show progress bar

        Returns:
            Numpy array of embeddings
        """
        return self.embed_texts(dataset.texts, show_progress=show_progress)


class CachedEmbedder:
    """
    Wrapper around embedders that provides caching functionality.
    """

    def __init__(self, embedder: BaseEmbedder, cache_dir: str = "cache/embeddings"):
        """
        Initialize cached embedder.

        Args:
            embedder: Base embedder to wrap
            cache_dir: Directory to store cached embeddings
        """
        self.embedder = embedder
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_path(self, texts: List[str]) -> Path:
        """Generate cache file path based on text content hash."""
        import hashlib

        # Create hash of all texts
        text_content = "".join(texts)
        text_hash = hashlib.md5(text_content.encode()).hexdigest()

        # Include model info in filename
        model_info = f"{self.embedder.model_name.replace('/', '_')}" # type: ignore
        filename = f"{model_info}_{text_hash}.pkl"

        return self.cache_dir / filename

    def embed_texts(self, texts: List[str], use_cache: bool = True) -> np.ndarray:
        """
        Embed texts with caching support.

        Args:
            texts: List of texts to embed
            use_cache: Whether to use cache

        Returns:
            Numpy array of embeddings
        """
        if not use_cache:
            return self.embedder.embed_texts(texts)

        cache_path = self._get_cache_path(texts)

        # Try to load from cache
        if cache_path.exists():
            try:
                logger.info(f"Loading embeddings from cache: {cache_path}")
                with open(cache_path, "rb") as f:
                    return pickle.load(f)
            except Exception as e:
                logger.warning(f"Failed to load from cache: {e}")

        # Generate embeddings
        embeddings = self.embedder.embed_texts(texts)

        # Save to cache
        try:
            logger.info(f"Saving embeddings to cache: {cache_path}")
            with open(cache_path, "wb") as f:
                pickle.dump(embeddings, f)
        except Exception as e:
            logger.warning(f"Failed to save to cache: {e}")

        return embeddings

    def embed_dataset(self, dataset: TextDataset, use_cache: bool = True) -> np.ndarray:
        """Embed dataset with caching."""
        return self.embed_texts(dataset.texts, use_cache=use_cache)

    def get_embedding_dimension(self) -> int:
        """Return embedding dimension."""
        return self.embedder.get_embedding_dimension()


class Embedder:
    """
    Factory class for creating embedders.
    """

    @staticmethod
    def create_camembertav2_embedder(
        max_length: int = 512,
        batch_size: int = 32,
        device: Optional[str] = None,
        pooling_strategy: str = "cls",
        normalize_embeddings: bool = True,
        use_cache: bool = True,
        cache_dir: Optional[str] = None,
    ) -> Union[TransformerEmbedder, CachedEmbedder]:
        """
        Create a CamemBERTav2 embedder with optimal settings.

        Args:
            max_length: Maximum sequence length
            batch_size: Batch size for processing
            device: Device to use
            pooling_strategy: Pooling strategy ('cls', 'mean', 'max')
            normalize_embeddings: Whether to normalize embeddings
            use_cache: Whether to use caching
            cache_dir: Cache directory

        Returns:
            Configured embedder instance
        """
        embedder = TransformerEmbedder(
            model_name="almanach/camembertav2-base",
            max_length=max_length,
            batch_size=batch_size,
            device=device,
            pooling_strategy=pooling_strategy,
            normalize_embeddings=normalize_embeddings,
            cache_dir=cache_dir,
        )

        if use_cache:
            cache_path = cache_dir or "cache/embeddings"
            return CachedEmbedder(embedder, cache_path)

        return embedder

    @staticmethod
    def create_transformer_embedder(
        model_name: str,
        max_length: int = 512,
        batch_size: int = 32,
        device: Optional[str] = None,
        pooling_strategy: str = "cls",
        normalize_embeddings: bool = True,
        use_cache: bool = True,
        cache_dir: Optional[str] = None,
    ) -> Union[TransformerEmbedder, CachedEmbedder]:
        """
        Create a generic transformer embedder.

        Args:
            model_name: Name of the transformer model
            max_length: Maximum sequence length
            batch_size: Batch size for processing
            device: Device to use
            pooling_strategy: Pooling strategy ('cls', 'mean', 'max')
            normalize_embeddings: Whether to normalize embeddings
            use_cache: Whether to use caching
            cache_dir: Cache directory

        Returns:
            Configured embedder instance
        """
        embedder = TransformerEmbedder(
            model_name=model_name,
            max_length=max_length,
            batch_size=batch_size,
            device=device,
            pooling_strategy=pooling_strategy,
            normalize_embeddings=normalize_embeddings,
            cache_dir=cache_dir,
        )

        if use_cache:
            cache_path = cache_dir or "cache/embeddings"
            return CachedEmbedder(embedder, cache_path)

        return embedder
