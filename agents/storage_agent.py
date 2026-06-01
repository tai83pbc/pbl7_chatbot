"""
Agent 6: Storage Agent
Implements database storage and management operations
"""

from typing import List, Dict, Any, Optional
from datetime import datetime
import json
import sqlite3
from pathlib import Path
from utils.logging import get_logger

logger = get_logger(__name__)


class StorageAgent:
    """
    Storage Agent - Agent 6 in the Agentic RAG system
    Manages database storage, caching, and persistent operations
    """

    def __init__(self, db_path: Optional[Path] = None):
        """
        Initialize Storage Agent

        Args:
            db_path: Path to SQLite database file
        """
        if db_path is None:
            db_path = Path("data") / "agentic_rag.db"

        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = None
        self._initialized = False

    def initialize(self) -> None:
        """Initialize the database connection and create tables"""
        if self._initialized:
            logger.info("Storage Agent already initialized")
            return

        logger.info("Initializing Storage Agent...")

        try:
            # Create database connection
            self.connection = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self.connection.row_factory = sqlite3.Row  # Enable dictionary access

            # Create tables
            self._create_tables()

            self._initialized = True
            logger.info(f"Storage Agent initialized with database: {self.db_path}")

        except Exception as e:
            logger.error(f"Failed to initialize Storage Agent: {e}")
            raise

    def _create_tables(self) -> None:
        """Create database tables if they don't exist"""
        cursor = self.connection.cursor()

        # Query history table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS query_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                query_type TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                success BOOLEAN,
                response_time REAL,
                error_message TEXT
            )
        """)

        # Search results table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS search_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_id INTEGER,
                title TEXT,
                url TEXT,
                snippet TEXT,
                source TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (query_id) REFERENCES query_history(id)
            )
        """)

        # Retrieved documents table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS retrieved_documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_id INTEGER,
                content TEXT,
                source TEXT,
                doc_type TEXT,
                relevance_score REAL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (query_id) REFERENCES query_history(id)
            )
        """)

        # Generated answers table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS generated_answers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_id INTEGER,
                answer TEXT,
                word_count INTEGER,
                sentence_count INTEGER,
                sources_used TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (query_id) REFERENCES query_history(id)
            )
        """)

        # Refined answers table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS refined_answers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_id INTEGER,
                original_answer_id INTEGER,
                refined_answer TEXT,
                improvement_score REAL,
                refinement_method TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (query_id) REFERENCES query_history(id),
                FOREIGN KEY (original_answer_id) REFERENCES generated_answers(id)
            )
        """)

        # Evaluation results table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS evaluation_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_id INTEGER,
                fcd REAL,
                fgr REAL,
                fdf REAL,
                ecs REAL,
                basic_ths REAL,
                extended_ths REAL,
                clarity_score REAL,
                overall_improvement REAL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (query_id) REFERENCES query_history(id)
            )
        """)

        # Cache table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS cache (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                cache_key TEXT UNIQUE NOT NULL,
                cache_value TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                expires_at DATETIME
            )
        """)

        # Learned knowledge table (for continuous learning)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS learned_knowledge (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT NOT NULL,
                answer TEXT NOT NULL,
                quality_score REAL,
                sources_used TEXT,
                learned_from_search BOOLEAN DEFAULT 0,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Create indexes for better performance
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_query_history_timestamp ON query_history(timestamp)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_cache_key ON cache(cache_key)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_cache_expires ON cache(expires_at)")

        self.connection.commit()
        logger.info("Database tables created successfully")

    def save_query(self, query: str, query_type: str = "standard",
                   success: bool = True, response_time: float = 0.0,
                   error_message: str = None) -> int:
        """
        Save query to database

        Args:
            query: User query
            query_type: Type of query (standard, medical, complex)
            success: Whether query was successful
            response_time: Response time in seconds
            error_message: Error message if failed

        Returns:
            Query ID
        """
        if not self._initialized:
            self.initialize()

        cursor = self.connection.cursor()

        cursor.execute("""
            INSERT INTO query_history (query, query_type, success, response_time, error_message)
            VALUES (?, ?, ?, ?, ?)
        """, (query, query_type, success, response_time, error_message))

        self.connection.commit()
        query_id = cursor.lastrowid

        logger.debug(f"Saved query {query_id}: {query[:50]}...")
        return query_id

    def save_search_results(self, query_id: int, results: List[Dict[str, Any]]) -> None:
        """
        Save search results to database

        Args:
            query_id: ID of the query
            results: List of search results
        """
        if not self._initialized:
            self.initialize()

        cursor = self.connection.cursor()

        for result in results:
            cursor.execute("""
                INSERT INTO search_results (query_id, title, url, snippet, source)
                VALUES (?, ?, ?, ?, ?)
            """, (
                query_id,
                result.get('title', ''),
                result.get('url', ''),
                result.get('snippet', ''),
                result.get('source', '')
            ))

        self.connection.commit()
        logger.debug(f"Saved {len(results)} search results for query {query_id}")
    def update_query_response_time(self, query_id: int, response_time: float) -> None:
        cursor = self.connection.cursor()
        cursor.execute("""
            UPDATE query_history 
            SET response_time = ? 
            WHERE id = ?
        """, (response_time, query_id))
        self.connection.commit()
    def save_retrieved_documents(self, query_id: int, documents: List[Dict[str, Any]]) -> None:
        """
        Save retrieved documents to database

        Args:
            query_id: ID of the query
            documents: List of retrieved documents
        """
        if not self._initialized:
            self.initialize()

        cursor = self.connection.cursor()

        for doc in documents:
            cursor.execute("""
                INSERT INTO retrieved_documents (query_id, content, source, doc_type, relevance_score)
                VALUES (?, ?, ?, ?, ?)
            """, (
                query_id,
                doc.get('content', ''),
                doc.get('metadata', {}).get('source', ''),
                doc.get('metadata', {}).get('type', ''),
                doc.get('score', 0.0)
            ))

        self.connection.commit()
        logger.debug(f"Saved {len(documents)} retrieved documents for query {query_id}")

    def save_generated_answer(self, query_id: int, answer: str,
                               word_count: int, sentence_count: int,
                               sources_used: List[Dict[str, Any]]) -> int:
        """
        Save generated answer to database

        Args:
            query_id: ID of the query
            answer: Generated answer
            word_count: Number of words in answer
            sentence_count: Number of sentences in answer
            sources_used: List of sources used (dictionaries with source info)

        Returns:
            Answer ID
        """
        if not self._initialized:
            self.initialize()

        cursor = self.connection.cursor()

        sources_json = json.dumps(sources_used)

        cursor.execute("""
            INSERT INTO generated_answers (query_id, answer, word_count, sentence_count, sources_used)
            VALUES (?, ?, ?, ?, ?)
        """, (query_id, answer, word_count, sentence_count, sources_json))

        self.connection.commit()
        answer_id = cursor.lastrowid

        logger.debug(f"Saved generated answer {answer_id} for query {query_id}")
        return answer_id

    def save_refined_answer(self, query_id: int, original_answer_id: int,
                            refined_answer: str, improvement_score: float,
                            refinement_method: str) -> int:
        """
        Save refined answer to database

        Args:
            query_id: ID of the query
            original_answer_id: ID of original answer
            refined_answer: Refined answer
            improvement_score: Improvement score
            refinement_method: Method used for refinement

        Returns:
            Refined answer ID
        """
        if not self._initialized:
            self.initialize()

        cursor = self.connection.cursor()

        cursor.execute("""
            INSERT INTO refined_answers (query_id, original_answer_id, refined_answer, improvement_score, refinement_method)
            VALUES (?, ?, ?, ?, ?)
        """, (query_id, original_answer_id, refined_answer, improvement_score, refinement_method))

        self.connection.commit()
        refined_id = cursor.lastrowid

        logger.debug(f"Saved refined answer {refined_id} for query {query_id}")
        return refined_id

    def save_evaluation_results(self, query_id: int, evaluation: Dict[str, Any]) -> None:
        """
        Save evaluation results to database

        Args:
            query_id: ID of the query
            evaluation: Evaluation results dictionary
        """
        if not self._initialized:
            self.initialize()

        cursor = self.connection.cursor()

        # Extract KPI metrics
        kpi_metrics = evaluation.get('kpi_metrics', {})
        ths_scores = evaluation.get('ths_scores', {})

        cursor.execute("""
            INSERT INTO evaluation_results (query_id, fcd, fgr, fdf, ecs, basic_ths, extended_ths, clarity_score, overall_improvement)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            query_id,
            kpi_metrics.get('fcd', 0.0),
            kpi_metrics.get('fgr', 0.0),
            kpi_metrics.get('fdf', 0.0),
            kpi_metrics.get('ecs', 0.0),
            ths_scores.get('basic_ths', 0.0),
            ths_scores.get('extended_ths', 0.0),
            kpi_metrics.get('clarity_score', 0.0),
            evaluation.get('overall_improvement', 0.0)
        ))

        self.connection.commit()
        logger.debug(f"Saved evaluation results for query {query_id}")

    def cache_get(self, key: str) -> Optional[Any]:
        """
        Get value from cache

        Args:
            key: Cache key

        Returns:
            Cached value or None if not found/expired
        """
        if not self._initialized:
            self.initialize()

        cursor = self.connection.cursor()

        # Clean expired cache entries
        cursor.execute("DELETE FROM cache WHERE expires_at < CURRENT_TIMESTAMP")

        # Get cached value
        cursor.execute("""
            SELECT cache_value FROM cache WHERE cache_key = ?
        """, (key,))

        row = cursor.fetchone()

        if row:
            value = json.loads(row['cache_value'])
            logger.debug(f"Cache hit for key: {key}")
            return value
        else:
            logger.debug(f"Cache miss for key: {key}")
            return None

    def cache_set(self, key: str, value: Any, ttl: int = 3600) -> None:
        """
        Set value in cache

        Args:
            key: Cache key
            value: Value to cache
            ttl: Time to live in seconds
        """
        if not self._initialized:
            self.initialize()

        cursor = self.connection.cursor()

        # Calculate expiration time
        from datetime import timedelta
        expires_at = datetime.now() + timedelta(seconds=ttl)

        # Convert value to JSON
        value_json = json.dumps(value)

        # Insert or update cache
        cursor.execute("""
            INSERT OR REPLACE INTO cache (cache_key, cache_value, expires_at)
            VALUES (?, ?, ?)
        """, (key, value_json, expires_at.isoformat()))

        self.connection.commit()
        logger.debug(f"Cached value for key: {key} (TTL: {ttl}s)")

    def get_query_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Get recent query history

        Args:
            limit: Maximum number of queries to return

        Returns:
            List of query history entries
        """
        if not self._initialized:
            self.initialize()

        cursor = self.connection.cursor()

        cursor.execute("""
            SELECT * FROM query_history
            ORDER BY timestamp DESC
            LIMIT ?
        """, (limit,))

        rows = cursor.fetchall()
        history = [dict(row) for row in rows]

        logger.debug(f"Retrieved {len(history)} query history entries")
        return history

    def get_query_stats(self) -> Dict[str, Any]:
        """
        Get query statistics

        Returns:
            Dictionary containing query statistics
        """
        if not self._initialized:
            self.initialize()

        cursor = self.connection.cursor()

        # Total queries
        cursor.execute("SELECT COUNT(*) as total FROM query_history")
        total_queries = cursor.fetchone()['total']

        # Successful queries
        cursor.execute("SELECT COUNT(*) as total FROM query_history WHERE success = 1")
        successful_queries = cursor.fetchone()['total']

        # Average response time
        cursor.execute("SELECT AVG(response_time) as avg_time FROM query_history WHERE response_time > 0")
        avg_response_time = cursor.fetchone()['avg_time'] or 0.0

        # Queries by type
        cursor.execute("""
            SELECT query_type, COUNT(*) as count
            FROM query_history
            GROUP BY query_type
        """)
        queries_by_type = {row['query_type']: row['count'] for row in cursor.fetchall()}

        stats = {
            'total_queries': total_queries,
            'successful_queries': successful_queries,
            'success_rate': successful_queries / total_queries if total_queries > 0 else 0.0,
            'average_response_time': avg_response_time,
            'queries_by_type': queries_by_type
        }

        logger.debug(f"Query statistics: {stats}")
        return stats

    def close(self) -> None:
        """Close database connection"""
        if self.connection:
            self.connection.close()
            self.connection = None
            logger.info("Database connection closed")

    def save_learned_knowledge(self, query: str, answer: str, quality_score: float,
                                sources_used: List[Dict[str, Any]] = None,
                                learned_from_search: bool = False) -> int:
        """
        Save high-quality query-answer pair to learned knowledge base

        Args:
            query: User query
            answer: High-quality answer (refined)
            quality_score: Quality score from refinement
            sources_used: Sources used in the answer
            learned_from_search: Whether this was learned from web search

        Returns:
            Learned knowledge ID
        """
        if not self._initialized:
            self.initialize()

        cursor = self.connection.cursor()

        sources_json = json.dumps(sources_used) if sources_used else '[]'

        cursor.execute("""
            INSERT INTO learned_knowledge (query, answer, quality_score, sources_used, learned_from_search)
            VALUES (?, ?, ?, ?, ?)
        """, (query, answer, quality_score, sources_json, learned_from_search))

        self.connection.commit()
        learned_id = cursor.lastrowid

        logger.info(f"Saved learned knowledge {learned_id} for query: {query[:50]}... (quality: {quality_score:.2f})")
        return learned_id

    def get_learned_knowledge(self, query: str = None, min_quality: float = 0.0,
                              limit: int = 10) -> List[Dict[str, Any]]:
        """
        Get learned knowledge entries

        Args:
            query: Optional query to search for (substring match)
            min_quality: Minimum quality score filter
            limit: Maximum number of entries to return

        Returns:
            List of learned knowledge entries
        """
        if not self._initialized:
            self.initialize()

        cursor = self.connection.cursor()

        sql = "SELECT * FROM learned_knowledge WHERE quality_score >= ?"
        params = [min_quality]

        if query:
            sql += " AND query LIKE ?"
            params.append(f"%{query}%")

        sql += " ORDER BY quality_score DESC, timestamp DESC LIMIT ?"
        params.append(limit)

        cursor.execute(sql, params)
        rows = cursor.fetchall()
        knowledge = [dict(row) for row in rows]

        logger.debug(f"Retrieved {len(knowledge)} learned knowledge entries")
        return knowledge

    def get_learning_stats(self) -> Dict[str, Any]:
        """
        Get learning statistics

        Returns:
            Dictionary containing learning statistics
        """
        if not self._initialized:
            self.initialize()

        cursor = self.connection.cursor()

        cursor.execute("SELECT COUNT(*) as total FROM learned_knowledge")
        total_learned = cursor.fetchone()['total']

        cursor.execute("SELECT COUNT(*) as total FROM learned_knowledge WHERE learned_from_search = 1")
        from_search = cursor.fetchone()['total']

        cursor.execute("SELECT AVG(quality_score) as avg_quality FROM learned_knowledge WHERE quality_score > 0")
        avg_quality = cursor.fetchone()['avg_quality'] or 0.0

        return {
            'total_learned': total_learned,
            'learned_from_search': from_search,
            'average_quality_score': avg_quality
        }

    def __enter__(self):
        """Context manager entry"""
        if not self._initialized:
            self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.close()

    def __del__(self):
        """Destructor"""
        self.close()