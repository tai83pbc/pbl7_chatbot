"""
Agent 1: Retriever Agent
Implements hybrid retrieval using BM25 and FAISS
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
from utils.logging import get_logger
from utils.text_processing import detect_topics, extract_medical_keywords
from retrieval import BM25Retriever, FAISSStore, HybridRetriever
from config import BM25_K, FAISS_K, TOP_K_FINAL, DATA_DIR, VECTOR_DB_DIR

logger = get_logger(__name__)


class RetrieverAgent:
    """
    Retriever Agent - Agent 1 in the Agentic RAG system
    Performs hybrid retrieval using BM25 (sparse) and FAISS (dense) search
    """

    def __init__(self, data_dir: Path = DATA_DIR, vector_db_dir: Path = VECTOR_DB_DIR):
        """
        Initialize Retriever Agent

        Args:
            data_dir: Directory containing data files
            vector_db_dir: Directory containing vector database
        """
        self.data_dir = data_dir
        self.vector_db_dir = vector_db_dir
        self.bm25_retriever = None
        self.faiss_store = None
        self.hybrid_retriever = None
        self._initialized = False

    def initialize(self) -> None:
        """Initialize the retriever components"""
        if self._initialized:
            logger.info("Retriever Agent already initialized")
            return

        logger.info("Initializing Retriever Agent...")

        try:
            # Initialize FAISS store
            logger.info("Loading FAISS vector database...")
            self.faiss_store = FAISSStore()
            self.faiss_store.load_from_directory(self.vector_db_dir)

            # Initialize BM25 retriever
            logger.info("Loading BM25 index...")
            self.bm25_retriever = BM25Retriever(k=BM25_K)

            # Load documents for BM25
            # For now, we'll use the same documents as FAISS
            # In production, you might want to load from a separate BM25 index file
            if self.faiss_store.documents and len(self.faiss_store.documents) > 0:
                self.bm25_retriever.from_texts(
                    self.faiss_store.documents,
                    self.faiss_store.metadatas
                )
                logger.info(f"BM25 index built from {len(self.faiss_store.documents)} documents")
            else:
                logger.warning("No documents available for BM25, using empty index")

            # Initialize hybrid retriever
            self.hybrid_retriever = HybridRetriever(
                self.bm25_retriever,
                self.faiss_store
            )

            self._initialized = True
            logger.info("Retriever Agent initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize Retriever Agent: {e}")
            raise

    def analyze_query(self, query: str) -> Dict[str, Any]:
        """
        Analyze query to extract topics and keywords

        Args:
            query: User query

        Returns:
            Dictionary containing query analysis
        """
        logger.debug(f"Analyzing query: {query[:50]}...")

        topics = detect_topics(query)
        keywords = extract_medical_keywords(query)

        analysis = {
            'original_query': query,
            'topics': topics,
            'entities': list(keywords.get('entities', [])),
            'nouns': list(keywords.get('nouns', [])),
            'adjectives': list(keywords.get('adjectives', [])),
            'keyword_string': keywords.get('keyword_string', '')
        }

        logger.debug(f"Query analysis: {analysis}")
        return analysis

    def retrieve(self, query: str, top_k: int = TOP_K_FINAL) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for query

        Args:
            query: User query
            top_k: Number of documents to retrieve

        Returns:
            List of retrieved documents with metadata
        """
        if not self._initialized:
            self.initialize()

        logger.info(f"Retrieving documents for query: {query[:50]}...")

        # Analyze query
        query_analysis = self.analyze_query(query)

        # Perform hybrid retrieval
        results = self.hybrid_retriever.retrieve(
            query=query,
            bm25_k=BM25_K,
            faiss_k=FAISS_K,
            top_k=top_k
        )

        # Add query analysis to results
        for result in results:
            result['query_analysis'] = query_analysis

        logger.info(f"Retrieved {len(results)} documents")
        return results

    def retrieve_with_debug(self, query: str, top_k: int = TOP_K_FINAL) -> Dict[str, Any]:
        """
        Retrieve documents with detailed debug information

        Args:
            query: User query
            top_k: Number of documents to retrieve

        Returns:
            Dictionary containing results and debug information
        """
        if not self._initialized:
            self.initialize()

        logger.info(f"Retrieving with debug for query: {query[:50]}...")

        # Analyze query
        query_analysis = self.analyze_query(query)

        # Get individual retriever results for debugging
        bm25_results = self.bm25_retriever.retrieve(query)[:BM25_K]
        faiss_results = self.faiss_store.retrieve(query, k=FAISS_K)

        # Get hybrid results
        hybrid_results = self.hybrid_retriever.retrieve(
            query=query,
            bm25_k=BM25_K,
            faiss_k=FAISS_K,
            top_k=top_k
        )

        debug_info = {
            'query_analysis': query_analysis,
            'bm25_results_count': len(bm25_results),
            'faiss_results_count': len(faiss_results),
            'hybrid_results_count': len(hybrid_results),
            'bm25_top_scores': [r['score'] for r in bm25_results[:3]],
            'faiss_top_scores': [r['score'] for r in faiss_results[:3]],
            'hybrid_top_scores': [r.get('rrf_score', 0) for r in hybrid_results[:3]]
        }

        return {
            'results': hybrid_results,
            'debug_info': debug_info
        }

    def __call__(self, query: str, top_k: int = TOP_K_FINAL) -> List[Dict[str, Any]]:
        """
        Alias for retrieve method

        Args:
            query: User query
            top_k: Number of documents to retrieve

        Returns:
            List of retrieved documents
        """
        return self.retrieve(query, top_k)