"""
Knowledge Base Agent for managing learned FAISS index
Handles continuous learning from web search results
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import pickle
from datetime import datetime
from utils.logging import get_logger
from config import EMBEDDING_MODEL, DEVICE, LEARNING_QUALITY_THRESHOLD

logger = get_logger(__name__)


class KnowledgeBaseAgent:
    """
    Knowledge Base Agent - Manages learned FAISS index
    Stores high-quality query-answer pairs for future retrieval
    """

    def __init__(self, kb_dir: Path = None):
        """
        Initialize Knowledge Base Agent

        Args:
            kb_dir: Directory to store knowledge base files
        """
        if kb_dir is None:
            kb_dir = Path("data") / "knowledge_base"

        self.kb_dir = kb_dir
        self.kb_dir.mkdir(parents=True, exist_ok=True)

        self.index_path = self.kb_dir / "learned_index.faiss"
        self.metadata_path = self.kb_dir / "learned_metadata.pkl"

        self.model = None
        self.index = None
        self.documents = []  # List of (query, answer) pairs
        self.metadatas = []  # Quality scores, timestamps, etc.
        self.dimension = None
        self._initialized = False

    def initialize(self) -> None:
        """Initialize the knowledge base"""
        if self._initialized:
            return

        logger.info("Initializing Knowledge Base Agent...")

        # Load embedding model
        self.model = SentenceTransformer(EMBEDDING_MODEL, device=DEVICE)
        self.dimension = self.model.get_sentence_embedding_dimension()

        # Load existing index if available
        if self.index_path.exists() and self.metadata_path.exists():
            self._load_index()
        else:
            # Create new empty index
            self.index = faiss.IndexFlatL2(self.dimension)
            self.documents = []
            self.metadatas = []

        self._initialized = True
        logger.info(f"Knowledge Base initialized with {len(self.documents)} entries")

    def _load_index(self) -> None:
        """Load existing FAISS index"""
        try:
            self.index = faiss.read_index(str(self.index_path))

            with open(self.metadata_path, 'rb') as f:
                data = pickle.load(f)
                self.documents = data.get('documents', [])
                self.metadatas = data.get('metadatas', [])

            logger.info(f"Loaded knowledge base with {len(self.documents)} entries")
        except Exception as e:
            logger.warning(f"Failed to load existing index: {e}, creating new one")
            self.index = faiss.IndexFlatL2(self.dimension)
            self.documents = []
            self.metadatas = []

    def _save_index(self) -> None:
        """Save FAISS index to disk"""
        try:
            faiss.write_index(self.index, str(self.index_path))

            with open(self.metadata_path, 'wb') as f:
                pickle.dump({
                    'documents': self.documents,
                    'metadatas': self.metadatas
                }, f)

            logger.debug(f"Saved knowledge base with {len(self.documents)} entries")
        except Exception as e:
            logger.error(f"Failed to save knowledge base: {e}")

    def add_entry(
        self,
        query: str,
        answer: str,
        quality_score: float,
        sources: List[Dict[str, Any]] = None,
        learned_from_search: bool = True
    ) -> bool:
        """
        Add a new entry to the knowledge base

        Args:
            query: User query
            answer: High-quality answer
            quality_score: Quality score from refinement
            sources: Sources used in the answer
            learned_from_search: Whether this was learned from web search

        Returns:
            True if added successfully
        """
        if not self._initialized:
            self.initialize()

        # Only add if quality is above threshold
        if quality_score < LEARNING_QUALITY_THRESHOLD:
            logger.debug(f"Quality score {quality_score:.2f} below threshold, not adding")
            return False

        # Create combined text for embedding
        combined_text = f"Query: {query}\nAnswer: {answer}"

        # Generate embedding
        embedding = self.model.encode([combined_text], normalize_embeddings=True).astype('float32')

        # Add to FAISS index
        self.index.add(embedding)

        # Store document and metadata
        self.documents.append({
            'query': query,
            'answer': answer,
            'combined_text': combined_text
        })

        self.metadatas.append({
            'quality_score': quality_score,
            'timestamp': datetime.now().isoformat(),
            'learned_from_search': learned_from_search,
            'sources': sources or []
        })

        # Save to disk
        self._save_index()

        logger.info(f"Added to knowledge base: {query[:50]}... (quality: {quality_score:.2f})")
        return True

    def search_similar(
        self,
        query: str,
        min_quality: float = 0.0,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Search for similar queries in the knowledge base

        Args:
            query: Query to search for
            min_quality: Minimum quality score filter
            top_k: Number of results to return

        Returns:
            List of similar entries with scores
        """
        if not self._initialized:
            self.initialize()

        if self.index.ntotal == 0:
            return []

        # Generate query embedding
        query_embedding = self.model.encode([query], normalize_embeddings=True).astype('float32')

        # Search
        distances, indices = self.index.search(query_embedding, min(top_k * 2, self.index.ntotal))

        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.documents) and idx < len(self.metadatas):
                metadata = self.metadatas[idx]
                if metadata['quality_score'] >= min_quality:
                    results.append({
                        'query': self.documents[idx]['query'],
                        'answer': self.documents[idx]['answer'],
                        'quality_score': metadata['quality_score'],
                        'timestamp': metadata['timestamp'],
                        'learned_from_search': metadata['learned_from_search'],
                        'sources': metadata.get('sources', []),
                        'distance': float(distance)
                    })

        return results[:top_k]

    def check_similar_query(
        self,
        query: str,
        similarity_threshold: float = 0.85
    ) -> Optional[Dict[str, Any]]:
        """
        Check if a similar query exists in the knowledge base

        Args:
            query: Query to check
            similarity_threshold: Minimum similarity to consider as match

        Returns:
            Best matching entry or None
        """
        results = self.search_similar(query, min_quality=LEARNING_QUALITY_THRESHOLD, top_k=1)

        if results:
            # Convert distance to similarity (L2 distance, lower is better)
            # Distance range roughly 0-100, convert to 0-1 similarity
            similarity = 1.0 - (results[0]['distance'] / 100.0)
            similarity = max(0.0, min(1.0, similarity))

            if similarity >= similarity_threshold:
                return {
                    **results[0],
                    'similarity': similarity
                }

        return None

    def evaluate_and_save(
        self,
        query: str,
        answer: str,
        refinement_result: Dict[str, Any],
        sources: List[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Evaluate answer quality and save if good enough

        Args:
            query: User query
            answer: Generated answer
            refinement_result: Result from RefinerAgent
            sources: Sources used

        Returns:
            Evaluation result with whether it was saved
        """
        if not self._initialized:
            self.initialize()

        refined_quality = refinement_result.get('refined_quality', {})
        base_quality_score = refined_quality.get('quality_score', 0.0)

        # Also consider semantic scores if available
        semantic_analysis = refined_quality.get('semantic_analysis', {})
        keyword_overlap = semantic_analysis.get('keyword_overlap_score', 0.0)
        embedding_sim = semantic_analysis.get('embedding_similarity_score', 0.0)
        cross_encoder = semantic_analysis.get('cross_encoder_relevance_score', 0.0)

        # Calculate weighted quality score
        # Only include cross_encoder if it was actually computed (not 0.0 by default)
        cross_encoder_weight = 0.2 if cross_encoder > 0 else 0

        total_weight = 0.3 + 0.2 + 0.3 + cross_encoder_weight
        if total_weight > 0:
            quality_score = (
                base_quality_score * 0.3 +
                keyword_overlap * 0.2 +
                embedding_sim * 0.3 +
                cross_encoder * cross_encoder_weight
            ) / total_weight  # Normalize by actual weights used
        else:
            quality_score = base_quality_score

        result = {
            'quality_score': quality_score,
            'above_threshold': quality_score >= LEARNING_QUALITY_THRESHOLD,
            'saved': False,
            'reason': '',
            'base_quality': base_quality_score,
            'keyword_overlap': keyword_overlap,
            'embedding_similarity': embedding_sim,
            'cross_encoder_score': cross_encoder
        }

        # Evaluate issues from refinement
        issues = refined_quality.get('issues', [])

        # Filter out cross-encoder issue if cross-encoder wasn't loaded
        if cross_encoder == 0.0:
            issues = [i for i in issues if 'cross-encoder' not in i.lower()]

        if issues:
            result['issues'] = issues
            result['reason'] = f"Has {len(issues)} quality issues"
        else:
            result['reason'] = "High quality answer"

        # Save if quality is good
        if result['above_threshold']:
            saved = self.add_entry(
                query=query,
                answer=answer,
                quality_score=quality_score,
                sources=sources,
                learned_from_search=True
            )
            result['saved'] = saved
            if saved:
                result['reason'] = "Saved to knowledge base"

        return result

    def get_statistics(self) -> Dict[str, Any]:
        """Get knowledge base statistics"""
        if not self._initialized:
            self.initialize()

        total_entries = len(self.documents)
        avg_quality = 0.0
        from_search = 0

        if self.metadatas:
            qualities = [m['quality_score'] for m in self.metadatas]
            avg_quality = sum(qualities) / len(qualities)
            from_search = sum(1 for m in self.metadatas if m.get('learned_from_search', False))

        return {
            'total_entries': total_entries,
            'average_quality': avg_quality,
            'from_web_search': from_search,
            'index_size': self.index.ntotal if self.index else 0
        }

    def __del__(self):
        """Cleanup - safely save index on deletion"""
        if self._initialized and self.index is not None and hasattr(self, 'documents'):
            try:
                if self.documents:  # Only save if we have data
                    self._save_index()
            except Exception:
                pass  # Ignore all errors during cleanup