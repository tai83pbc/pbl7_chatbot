"""
BM25 retrieval implementation
"""

from typing import List, Dict, Any
from rank_bm25 import BM25Okapi
import json
from pathlib import Path
from utils.logging import get_logger
from utils.text_processing import normalize_text

logger = get_logger(__name__)


class BM25Retriever:
    """
    BM25 retriever for sparse keyword-based search
    """

    def __init__(self, k: int = 15):
        """
        Initialize BM25 retriever

        Args:
            k: Number of documents to retrieve
        """
        self.k = k
        self.bm25 = None
        self.documents = []
        self.metadatas = []

    def from_texts(self, texts: List[str], metadatas: List[Dict[str, Any]] = None) -> 'BM25Retriever':
        """
        Create BM25 index from texts

        Args:
            texts: List of document texts
            metadatas: List of metadata dictionaries

        Returns:
            Self for method chaining
        """
        logger.info(f"Building BM25 index from {len(texts)} documents")

        # Normalize and tokenize texts
        tokenized_corpus = []
        for text in texts:
            normalized = normalize_text(text)
            tokens = normalized.split()
            tokenized_corpus.append(tokens)

        self.documents = texts
        self.metadatas = metadatas if metadatas else [{} for _ in texts]

        # Initialize BM25
        self.bm25 = BM25Okapi(tokenized_corpus)

        logger.info("BM25 index built successfully")
        return self

    def load_from_file(self, file_path: Path) -> 'BM25Retriever':
        """
        Load BM25 index from file

        Args:
            file_path: Path to saved BM25 index

        Returns:
            Self for method chaining
        """
        logger.info(f"Loading BM25 index from {file_path}")

        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.documents = data['documents']
        self.metadatas = data['metadatas']
        tokenized_corpus = data['tokenized_corpus']

        self.bm25 = BM25Okapi(tokenized_corpus)

        logger.info("BM25 index loaded successfully")
        return self

    def save_to_file(self, file_path: Path) -> None:
        """
        Save BM25 index to file

        Args:
            file_path: Path to save BM25 index
        """
        logger.info(f"Saving BM25 index to {file_path}")

        data = {
            'documents': self.documents,
            'metadatas': self.metadatas,
            'tokenized_corpus': self.bm25.corpus
        }

        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info("BM25 index saved successfully")

    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        """
        Retrieve top-k documents for query

        Args:
            query: Search query

        Returns:
            List of retrieved documents with metadata
        """
        if self.bm25 is None:
            raise ValueError("BM25 index not initialized. Call from_texts() or load_from_file() first.")

        # Normalize and tokenize query
        normalized_query = normalize_text(query)
        tokenized_query = normalized_query.split()

        # Get scores
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = scores.argsort()[-self.k:][::-1]

        # Build results
        results = []
        for idx in top_indices:
            result = {
                'content': self.documents[idx],
                'metadata': self.metadatas[idx],
                'score': float(scores[idx])
            }
            results.append(result)

        logger.debug(f"Retrieved {len(results)} documents for query: {query[:50]}...")
        return results

    def __call__(self, query: str) -> List[Dict[str, Any]]:
        """
        Alias for retrieve method

        Args:
            query: Search query

        Returns:
            List of retrieved documents
        """
        return self.retrieve(query)