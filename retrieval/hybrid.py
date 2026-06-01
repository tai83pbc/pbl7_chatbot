"""
Hybrid retrieval system combining BM25 and FAISS
"""

from typing import List, Dict, Any, Optional, Set
import math
from utils.logging import get_logger
from utils.text_processing import content_hash, deduplicate_documents
from config import RRF_K_CONSTANT, TOP_K_RERANK

logger = get_logger(__name__)


class HybridRetriever:
    """
    Hybrid retriever combining BM25 (sparse) and FAISS (dense) retrieval
    Uses Reciprocal Rank Fusion (RRF) to merge results
    """

    def __init__(self, bm25_retriever, faiss_store, k_constant: int = RRF_K_CONSTANT):
        """
        Initialize hybrid retriever

        Args:
            bm25_retriever: BM25Retriever instance
            faiss_store: FAISSStore instance
            k_constant: RRF constant for fusion
        """
        self.bm25 = bm25_retriever
        self.faiss = faiss_store
        self.k_constant = k_constant

    def reciprocal_rank_fusion(
        self,
        ranked_lists: List[List[Dict[str, Any]]],
        k: int = RRF_K_CONSTANT
    ) -> List[Dict[str, Any]]:
        """
        Reciprocal Rank Fusion (Cormack et al. 2009)
        Combines multiple ranked lists using RRF scoring

        Args:
            ranked_lists: List of ranked document lists
            k: RRF constant

        Returns:
            Fused ranked list
        """
        scores: Dict[str, float] = {}
        doc_map: Dict[str, Dict[str, Any]] = {}

        for ranked in ranked_lists:
            for rank, doc in enumerate(ranked, start=1):
                # Use content hash as document identifier
                doc_content = doc.get('content', '')
                h = content_hash(doc_content)

                # RRF score: 1 / (k + rank)
                scores[h] = scores.get(h, 0.0) + 1.0 / (k + rank)
                doc_map[h] = doc

        # Sort by RRF score (descending)
        fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        # Return documents in fused order
        return [doc_map[h] for h, _ in fused]

    def retrieve(
        self,
        query: str,
        bm25_k: int = 15,
        faiss_k: int = 15,
        top_k: int = 5,
        deduplicate: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Retrieve documents using hybrid approach

        Args:
            query: Search query
            bm25_k: Number of documents to retrieve from BM25
            faiss_k: Number of documents to retrieve from FAISS
            top_k: Final number of documents to return
            deduplicate: Whether to remove duplicate documents

        Returns:
            List of retrieved documents
        """
        logger.info(f"Hybrid retrieval for query: {query[:50]}...")

        # Retrieve from both systems
        logger.debug("Retrieving from BM25...")
        bm25_results = self.bm25.retrieve(query)[:bm25_k]

        logger.debug("Retrieving from FAISS...")
        faiss_results = self.faiss.retrieve(query, k=faiss_k)

        # Deduplicate if requested
        if deduplicate:
            logger.debug("Deduplicating results...")
            all_results = bm25_results + faiss_results
            unique_results = []
            seen_hashes = set()

            for result in all_results:
                h = content_hash(result['content'])
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    unique_results.append(result)

            # Split back into two lists for fusion
            bm25_hashes = {content_hash(r['content']) for r in bm25_results}
            bm25_deduped = [r for r in unique_results if content_hash(r['content']) in bm25_hashes]
            faiss_deduped = [r for r in unique_results if content_hash(r['content']) not in bm25_hashes]

            bm25_results = bm25_deduped
            faiss_results = faiss_deduped

        # Fuse results using RRF
        logger.debug("Fusing results with RRF...")
        fused_results = self.reciprocal_rank_fusion(
            [bm25_results, faiss_results],
            k=self.k_constant
        )

        # Return top-k results
        final_results = fused_results[:top_k]

        logger.info(f"Retrieved {len(final_results)} documents (BM25: {len(bm25_results)}, FAISS: {len(faiss_results)})")
        return final_results

    def retrieve_with_scores(
        self,
        query: str,
        bm25_k: int = 15,
        faiss_k: int = 15,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Retrieve documents with RRF scores

        Args:
            query: Search query
            bm25_k: Number of documents to retrieve from BM25
            faiss_k: Number of documents to retrieve from FAISS
            top_k: Final number of documents to return

        Returns:
            List of retrieved documents with RRF scores
        """
        # Get base results
        results = self.retrieve(query, bm25_k, faiss_k, top_k)

        # Add RRF scores
        for i, result in enumerate(results):
            result['rrf_score'] = 1.0 / (self.k_constant + i + 1)

        return results

    def __call__(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Alias for retrieve method

        Args:
            query: Search query
            k: Number of documents to retrieve

        Returns:
            List of retrieved documents
        """
        return self.retrieve(query, top_k=k)