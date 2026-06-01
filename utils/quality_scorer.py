"""
Quality Scorer Module for Medical RAG System
Scores and ranks web search results based on relevance, authority, and freshness
"""

from typing import Dict, List, Any, Optional
import re
from datetime import datetime, timedelta
from urllib.parse import urlparse
import logging

logger = logging.getLogger(__name__)


class QualityScorer:
    """
    Scores and ranks web search results based on multiple factors
    """

    def __init__(self):
        """Initialize quality scorer with authority rankings"""
        # Medical source authority scores (0.0 to 1.0)
        self.source_authority = {
            'mayoclinic.org': 1.0,
            'nih.gov': 1.0,
            'cdc.gov': 1.0,
            'who.int': 1.0,
            'medlineplus.gov': 0.95,
            'ncbi.nlm.nih.gov': 0.95,
            'pubmed.ncbi.nlm.nih.gov': 0.95,
            'webmd.com': 0.85,
            'healthline.com': 0.85,
            'drugs.com': 0.80,
            'medicalnewstoday.com': 0.75,
            'verywellhealth.com': 0.70,
            'health.harvard.edu': 0.90,
            'hopkinsmedicine.org': 0.90,
            'clevelandclinic.org': 0.90,
        }

        # Default authority for unknown sources
        self.default_authority = 0.5

        # Weights for final score calculation
        self.weights = {
            'relevance': 0.5,
            'authority': 0.3,
            'freshness': 0.2
        }

    def calculate_relevance_score(
        self,
        query: str,
        content: str,
        title: str = "",
        summary: str = ""
    ) -> float:
        """
        Calculate relevance score based on query-content matching

        Args:
            query: User query
            content: Document content
            title: Document title
            summary: Document summary

        Returns:
            Relevance score (0.0 to 1.0)
        """
        query_lower = query.lower()
        query_terms = set(re.findall(r'\b\w+\b', query_lower))

        # Remove common stop words
        stop_words = {'what', 'is', 'are', 'the', 'a', 'an', 'how', 'why', 'when', 'where', 'who'}
        query_terms = query_terms - stop_words

        if not query_terms:
            return 0.5

        # Calculate term frequency in different parts
        title_lower = title.lower()
        summary_lower = summary.lower()
        content_lower = content.lower()

        # Count matches in title (highest weight)
        title_matches = sum(1 for term in query_terms if term in title_lower)
        title_score = min(title_matches / len(query_terms), 1.0)

        # Count matches in summary (medium weight)
        summary_matches = sum(1 for term in query_terms if term in summary_lower)
        summary_score = min(summary_matches / len(query_terms), 1.0)

        # Count matches in content (lower weight)
        content_matches = sum(1 for term in query_terms if term in content_lower)
        content_score = min(content_matches / len(query_terms), 1.0)

        # Weighted combination
        relevance = (
            0.5 * title_score +
            0.3 * summary_score +
            0.2 * content_score
        )

        # Boost if query appears as exact phrase
        if query_lower in title_lower:
            relevance = min(relevance + 0.2, 1.0)
        elif query_lower in summary_lower:
            relevance = min(relevance + 0.1, 1.0)

        return relevance

    def calculate_authority_score(self, url: str, source: str = "") -> float:
        """
        Calculate authority score based on source domain

        Args:
            url: Document URL
            source: Source name (optional)

        Returns:
            Authority score (0.0 to 1.0)
        """
        try:
            domain = urlparse(url).netloc.lower()

            # Check exact domain match
            if domain in self.source_authority:
                return self.source_authority[domain]

            # Check if any known domain is in the URL
            for known_domain, score in self.source_authority.items():
                if known_domain in domain:
                    return score

            # Check for .gov or .edu domains (generally authoritative)
            if domain.endswith('.gov'):
                return 0.85
            elif domain.endswith('.edu'):
                return 0.80

            # Default authority
            return self.default_authority

        except Exception as e:
            logger.warning(f"Failed to calculate authority for {url}: {e}")
            return self.default_authority

    def calculate_freshness_score(
        self,
        published_date: Optional[str] = None,
        modified_date: Optional[str] = None
    ) -> float:
        """
        Calculate freshness score based on publication/modification date

        Args:
            published_date: Publication date (ISO format)
            modified_date: Last modified date (ISO format)

        Returns:
            Freshness score (0.0 to 1.0)
        """
        try:
            # Use modified date if available, otherwise published date
            date_str = modified_date or published_date

            if not date_str:
                # No date information, assume moderate freshness
                return 0.6

            # Parse date
            try:
                date = datetime.fromisoformat(date_str.replace('Z', '+00:00'))
            except:
                # Try alternative parsing
                date = datetime.strptime(date_str[:10], '%Y-%m-%d')

            # Calculate age in days
            age_days = (datetime.now() - date.replace(tzinfo=None)).days

            # Score based on age
            if age_days < 30:  # Less than 1 month
                return 1.0
            elif age_days < 90:  # Less than 3 months
                return 0.9
            elif age_days < 180:  # Less than 6 months
                return 0.8
            elif age_days < 365:  # Less than 1 year
                return 0.7
            elif age_days < 730:  # Less than 2 years
                return 0.6
            elif age_days < 1825:  # Less than 5 years
                return 0.5
            else:  # Older than 5 years
                return 0.4

        except Exception as e:
            logger.warning(f"Failed to calculate freshness: {e}")
            return 0.6

    def calculate_combined_score(
        self,
        relevance: float,
        authority: float,
        freshness: float
    ) -> float:
        """
        Calculate combined quality score

        Args:
            relevance: Relevance score
            authority: Authority score
            freshness: Freshness score

        Returns:
            Combined score (0.0 to 1.0)
        """
        return (
            self.weights['relevance'] * relevance +
            self.weights['authority'] * authority +
            self.weights['freshness'] * freshness
        )

    def score_result(
        self,
        query: str,
        result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Score a single search result

        Args:
            query: User query
            result: Search result dictionary

        Returns:
            Result with added scoring information
        """
        # Extract fields
        url = result.get('url', '')
        title = result.get('title', '')
        summary = result.get('summary', '')
        content = result.get('content', '')
        source = result.get('source', '')
        published_date = result.get('metadata', {}).get('published_date')
        modified_date = result.get('metadata', {}).get('modified_date')

        # Calculate individual scores
        relevance_score = self.calculate_relevance_score(
            query, content, title, summary
        )
        authority_score = self.calculate_authority_score(url, source)
        freshness_score = self.calculate_freshness_score(
            published_date, modified_date
        )

        # Calculate combined score
        combined_score = self.calculate_combined_score(
            relevance_score, authority_score, freshness_score
        )

        # Add scores to result
        result['scores'] = {
            'relevance': round(relevance_score, 3),
            'authority': round(authority_score, 3),
            'freshness': round(freshness_score, 3),
            'combined': round(combined_score, 3)
        }

        return result

    def score_and_rank_results(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Score and rank multiple search results

        Args:
            query: User query
            results: List of search results
            top_k: Number of top results to return

        Returns:
            Ranked list of results with scores
        """
        # Score each result
        scored_results = []
        for result in results:
            try:
                scored_result = self.score_result(query, result)
                scored_results.append(scored_result)
            except Exception as e:
                logger.error(f"Failed to score result {result.get('url')}: {e}")
                continue

        # Sort by combined score (descending)
        ranked_results = sorted(
            scored_results,
            key=lambda x: x.get('scores', {}).get('combined', 0),
            reverse=True
        )

        # Return top k
        return ranked_results[:top_k]
