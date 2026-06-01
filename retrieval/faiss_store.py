"""
FAISS vector store implementation
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from utils.logging import get_logger
from utils.text_processing import normalize_text
from config import EMBEDDING_MODEL, DEVICE

logger = get_logger(__name__)


class FAISSStore:
    """
    FAISS-based vector store for dense semantic search
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL, device: str = DEVICE):
        """
        Initialize FAISS store

        Args:
            model_name: Name of sentence transformer model
            device: Device to run model on ('cpu' or 'cuda')
        """
        self.model_name = model_name
        self.device = device
        self.model = None
        self.index = None
        self.documents = []
        self.metadatas = []
        self.dimension = None

    def _load_model(self) -> None:
        """Load sentence transformer model if not already loaded"""
        if self.model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name, device=self.device)
            self.dimension = self.model.get_sentence_embedding_dimension()
            logger.info(f"Model loaded. Embedding dimension: {self.dimension}")

    def from_texts(self, texts: List[str], metadatas: List[Dict[str, Any]] = None) -> 'FAISSStore':
        """
        Create FAISS index from texts

        Args:
            texts: List of document texts
            metadatas: List of metadata dictionaries

        Returns:
            Self for method chaining
        """
        logger.info(f"Building FAISS index from {len(texts)} documents")

        self._load_model()

        # Generate embeddings
        logger.info("Generating embeddings...")
        embeddings = self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=True
        )

        # Create FAISS index
        self.dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(embeddings.astype('float32'))

        self.documents = texts
        self.metadatas = metadatas if metadatas else [{} for _ in texts]

        logger.info(f"FAISS index built successfully. Total vectors: {self.index.ntotal}")
        return self

    def load_from_directory(self, directory: Path) -> 'FAISSStore':
        """
        Load FAISS index from directory

        Args:
            directory: Path to directory containing index files

        Returns:
            Self for method chaining
        """
        logger.info(f"Loading FAISS index from {directory}")

        self._load_model()

        # Load FAISS index
        index_path = directory / "index.faiss"
        self.index = faiss.read_index(str(index_path))

        # Load documents and metadata
        import pickle
        metadata_path = directory / "index.pkl"
        with open(metadata_path, 'rb') as f:
            data = pickle.load(f)

        # Handle different data formats
        if isinstance(data, dict):
            self.documents = data.get('documents', [])
            self.metadatas = data.get('metadatas', [])
        elif isinstance(data, tuple) and len(data) >= 2:
            # Handle LangChain FAISS format (InMemoryDocstore, index_to_id_map)
            docstore = data[0]
            index_to_id_map = data[1]

            # Check if this is LangChain format
            if hasattr(docstore, '_dict') and isinstance(index_to_id_map, dict):
                logger.info("Detected LangChain FAISS format, extracting documents...")
                self.documents = []
                self.metadatas = []

                # Iterate through index_to_id_map in order
                for idx in sorted(index_to_id_map.keys()):
                    doc_id = index_to_id_map[idx]
                    if doc_id in docstore._dict:
                        doc = docstore._dict[doc_id]
                        self.documents.append(doc.page_content)
                        self.metadatas.append(doc.metadata)
            else:
                # Handle tuple format (documents, metadatas)
                self.documents = list(data[0]) if isinstance(data[0], (list, tuple)) else []
                self.metadatas = list(data[1]) if len(data) > 1 and isinstance(data[1], (list, tuple)) else []
        else:
            # Handle list format
            self.documents = list(data) if isinstance(data, (list, tuple)) else []
            self.metadatas = []

        self.dimension = self.index.d

        logger.info(f"FAISS index loaded successfully. Total vectors: {self.index.ntotal}")
        return self

    def save_to_directory(self, directory: Path) -> None:
        """
        Save FAISS index to directory

        Args:
            directory: Path to directory to save index files
        """
        logger.info(f"Saving FAISS index to {directory}")

        directory.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        index_path = directory / "index.faiss"
        faiss.write_index(self.index, str(index_path))

        # Save documents and metadata
        import pickle
        metadata_path = directory / "index.pkl"
        data = {
            'documents': self.documents,
            'metadatas': self.metadatas
        }
        with open(metadata_path, 'wb') as f:
            pickle.dump(data, f)

        logger.info("FAISS index saved successfully")

    def retrieve(self, query: str, k: int = 15) -> List[Dict[str, Any]]:
        """
        Retrieve top-k documents for query

        Args:
            query: Search query
            k: Number of documents to retrieve

        Returns:
            List of retrieved documents with metadata
        """
        if self.index is None:
            raise ValueError("FAISS index not initialized. Call from_texts() or load_from_directory() first.")

        # Generate query embedding
        query_embedding = self.model.encode(
            [query],
            normalize_embeddings=True
        ).astype('float32')

        # Search
        distances, indices = self.index.search(query_embedding, k)

        # Build results
        results = []
        for i, (idx, distance) in enumerate(zip(indices[0], distances[0])):
            if idx < len(self.documents):
                result = {
                    'content': self.documents[idx],
                    'metadata': self.metadatas[idx],
                    'score': float(distance)  # L2 distance (lower is better)
                }
                results.append(result)

        logger.debug(f"Retrieved {len(results)} documents for query: {query[:50]}...")
        return results

    def similarity_search(self, query: str, k: int = 15) -> List[Dict[str, Any]]:
        """
        Alias for retrieve method

        Args:
            query: Search query
            k: Number of documents to retrieve

        Returns:
            List of retrieved documents
        """
        return self.retrieve(query, k)

    def __call__(self, query: str, k: int = 15) -> List[Dict[str, Any]]:
        """
        Alias for retrieve method

        Args:
            query: Search query
            k: Number of documents to retrieve

        Returns:
            List of retrieved documents
        """
        return self.retrieve(query, k)