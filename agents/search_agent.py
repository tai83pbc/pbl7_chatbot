"""
Agent 5: Search Agent
Implements web search with real content crawling, extraction, and quality scoring
"""

from typing import List, Dict, Any, Optional
import requests
from datetime import datetime
from urllib.parse import urlparse
from utils.logging import get_logger
from utils.text_processing import normalize_text, count_words
from utils.web_crawler import WebCrawler
from utils.content_extractor import ContentExtractor
from utils.quality_scorer import QualityScorer
from utils.search_parser import SearchResultsParser
from config import CONFIDENCE_THETA

# Try to import ddgs library (formerly duckduckgo-search)
try:
    from ddgs import DDGS
    DDGS_AVAILABLE = True
except ImportError:
    try:
        # Fallback to old package name
        from duckduckgo_search import DDGS
        DDGS_AVAILABLE = True
    except ImportError:
        DDGS_AVAILABLE = False

logger = get_logger(__name__)


class SearchAgent:
    """
    Search Agent - Agent 5 in the Agentic RAG system
    Performs web search with real content crawling, extraction, and quality scoring
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        search_engine: str = "duckduckgo",
        enable_crawling: bool = True,
        max_crawl_workers: int = 3
    ):
        """
        Initialize Search Agent

        Args:
            api_key: API key for search service (optional for some engines)
            search_engine: Search engine to use ("duckduckgo", "google", "bing")
            enable_crawling: Whether to crawl actual content from URLs
            max_crawl_workers: Maximum number of concurrent crawl workers
        """
        self.api_key = api_key
        self.search_engine = search_engine
        self.enable_crawling = enable_crawling
        self.max_crawl_workers = max_crawl_workers
        self._initialized = False

        # Initialize components
        self.crawler = None
        self.extractor = None
        self.scorer = None
        self.search_parser = None

    def initialize(self) -> None:
        """Initialize the search agent and its components"""
        if self._initialized:
            logger.info("Search Agent already initialized")
            return

        logger.info("Initializing Search Agent...")

        # Validate search engine
        if self.search_engine not in ["duckduckgo", "google", "bing"]:
            logger.warning(f"Unknown search engine: {self.search_engine}, using duckduckgo")
            self.search_engine = "duckduckgo"

        # Check API key requirements
        if self.search_engine in ["google", "bing"] and not self.api_key:
            logger.warning(f"{self.search_engine} requires API key, falling back to duckduckgo")
            self.search_engine = "duckduckgo"

        # Initialize crawler
        if self.enable_crawling:
            self.crawler = WebCrawler(
                timeout=15,
                max_retries=4,
                delay_between_requests=2.0
            )
            logger.info("Web crawler initialized")

        # Initialize content extractor
        self.extractor = ContentExtractor()
        logger.info("Content extractor initialized")

        # Initialize quality scorer
        self.scorer = QualityScorer()
        logger.info("Quality scorer initialized")

        # Initialize search results parser
        self.search_parser = SearchResultsParser()
        logger.info("Search results parser initialized")

        self._initialized = True
        logger.info(f"Search Agent initialized with {self.search_engine}")

    def duckduckgo_search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """
        Perform search using DuckDuckGo (free, no API key required)
        Uses duckduckgo-search library for better results

        Args:
            query: Search query
            max_results: Maximum number of results

        Returns:
            List of search results with URLs
        """
        logger.info(f"Performing DuckDuckGo search for: {query[:50]}...")

        results = []

        try:
            if DDGS_AVAILABLE:
                # Use duckduckgo-search library (better results)
                logger.info("Using duckduckgo-search library")

                with DDGS() as ddgs:
                    search_results = ddgs.text(
                        query,
                        max_results=max_results * 2  # Get more results to filter
                    )

                    for item in search_results:
                        # Extract domain for source identification
                        domain = urlparse(item.get('href', '')).netloc

                        # Determine source name
                        source = 'DuckDuckGo'
                        if 'mayoclinic.org' in domain:
                            source = 'Mayo Clinic'
                        elif 'webmd.com' in domain:
                            source = 'WebMD'
                        elif 'medlineplus.gov' in domain:
                            source = 'MedlinePlus'
                        elif 'drugs.com' in domain:
                            source = 'Drugs.com'
                        elif 'nih.gov' in domain or 'ncbi.nlm.nih.gov' in domain:
                            source = 'NIH'
                        elif 'cdc.gov' in domain:
                            source = 'CDC'

                        results.append({
                            'title': item.get('title', ''),
                            'url': item.get('href', ''),
                            'snippet': item.get('body', ''),
                            'source': source,
                            'type': 'web'
                        })

                        if len(results) >= max_results:
                            break

                logger.info(f"Found {len(results)} results using duckduckgo-search library")

            else:
                # Fallback to DuckDuckGo API (limited results)
                logger.info("Using DuckDuckGo API (install duckduckgo-search for better results)")

                url = "https://api.duckduckgo.com/"
                params = {
                    'q': query,
                    'format': 'json'
                }

                response = requests.get(url, params=params, timeout=10)
                response.raise_for_status()
                data = response.json()

                # Extract abstract if available
                if data.get('Abstract') and data.get('AbstractURL'):
                    results.append({
                        'title': data.get('Heading', query),
                        'url': data.get('AbstractURL', ''),
                        'snippet': data.get('Abstract', ''),
                        'source': data.get('AbstractSource', 'DuckDuckGo'),
                        'type': 'abstract'
                    })

                # Extract related topics
                if data.get('RelatedTopics'):
                    for topic in data.get('RelatedTopics', [])[:max_results]:
                        if isinstance(topic, dict) and topic.get('Text') and topic.get('FirstURL'):
                            results.append({
                                'title': topic.get('Text', '').split(' - ')[0],
                                'url': topic.get('FirstURL', ''),
                                'snippet': topic.get('Text', ''),
                                'source': 'DuckDuckGo',
                                'type': 'related'
                            })

                logger.info(f"Found {len(results)} results from DuckDuckGo API")

            return results[:max_results]

        except Exception as e:
            logger.error(f"DuckDuckGo search failed: {e}")
            return []

    def _get_medical_source_urls(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """
        Get URLs from reputable medical sources using site-filtered searches

        NOTE: This method is deprecated in favor of direct DuckDuckGo results.
        Returning empty list to avoid search page crawling issues.

        Args:
            query: Search query
            max_results: Maximum number of results

        Returns:
            Empty list (deprecated method)
        """
        logger.info("Skipping search page fallback - relying on DuckDuckGo API results only")
        return []

    def google_search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """
        Perform search using Google Custom Search API

        Args:
            query: Search query
            max_results: Maximum number of results

        Returns:
            List of search results
        """
        logger.info(f"Performing Google search for: {query[:50]}...")

        if not self.api_key:
            logger.error("Google search requires API key")
            return []

        try:
            # Google Custom Search API
            url = "https://www.googleapis.com/customsearch/v1"
            params = {
                'key': self.api_key,
                'cx': 'YOUR_SEARCH_ENGINE_ID',  # Need to configure
                'q': query,
                'num': max_results
            }

            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            results = []
            for item in data.get('items', []):
                results.append({
                    'title': item.get('title', ''),
                    'url': item.get('link', ''),
                    'snippet': item.get('snippet', ''),
                    'source': 'Google',
                    'type': 'web'
                })

            logger.info(f"Found {len(results)} results from Google")
            return results

        except Exception as e:
            logger.error(f"Google search failed: {e}")
            return []

    def bing_search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """
        Perform search using Bing Search API

        Args:
            query: Search query
            max_results: Maximum number of results

        Returns:
            List of search results
        """
        logger.info(f"Performing Bing search for: {query[:50]}...")

        if not self.api_key:
            logger.error("Bing search requires API key")
            return []

        try:
            # Bing Search API
            url = "https://api.bing.microsoft.com/v7.0/search"
            headers = {
                'Ocp-Apim-Subscription-Key': self.api_key
            }
            params = {
                'q': query,
                'count': max_results
            }

            response = requests.get(url, headers=headers, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            results = []
            for item in data.get('webPages', {}).get('value', []):
                results.append({
                    'title': item.get('name', ''),
                    'url': item.get('url', ''),
                    'snippet': item.get('snippet', ''),
                    'source': 'Bing',
                    'type': 'web'
                })

            logger.info(f"Found {len(results)} results from Bing")
            return results

        except Exception as e:
            logger.error(f"Bing search failed: {e}")
            return []

    def _is_search_page(self, url: str) -> bool:
        """
        Check if URL is a search results page

        Args:
            url: URL to check

        Returns:
            True if URL is a search results page
        """
        search_indicators = ['/search', 'search?', 'searchterm=', 'query=', 'q=']
        url_lower = url.lower()
        return any(indicator in url_lower for indicator in search_indicators)

    def crawl_and_extract(self, search_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Crawl URLs and extract structured content
        If URL is a search results page, parse it to get article URLs first

        Args:
            search_results: List of search results with URLs

        Returns:
            List of results with crawled and extracted content
        """
        if not self.enable_crawling or not self.crawler:
            logger.warning("Crawling disabled, returning search results as-is")
            return search_results

        logger.info(f"Processing {len(search_results)} URLs...")

        enriched_results = []

        for result in search_results:
            url = result.get('url')
            if not url:
                logger.warning("Result missing URL, skipping")
                continue

            try:
                # Check if this is a search results page
                if self._is_search_page(url):
                    logger.info(f"Detected search results page: {url[:60]}...")

                    # Crawl the search results page
                    search_page_result = self.crawler.crawl(url)

                    if not search_page_result or not search_page_result.get('success'):
                        logger.warning(f"Failed to crawl search page {url}")
                        enriched_results.append(result)
                        continue

                    # Parse search results to extract article URLs
                    article_urls = self.search_parser.parse(
                        search_page_result.get('content', ''),
                        url
                    )

                    if not article_urls:
                        logger.warning(f"No article URLs found in search page {url}")
                        enriched_results.append(result)
                        continue

                    logger.info(f"Found {len(article_urls)} article URLs from search page")

                    # Crawl each article URL
                    for article in article_urls[:3]:  # Limit to top 3 articles per search page
                        article_url = article.get('url')
                        if not article_url:
                            continue

                        try:
                            # Crawl article
                            article_crawl_result = self.crawler.crawl(article_url)

                            if not article_crawl_result or not article_crawl_result.get('success'):
                                logger.warning(f"Failed to crawl article {article_url}")
                                continue

                            # Extract structured content - pass raw BeautifulSoup for HTML parsing
                            extracted = self.extractor.extract(
                                article_crawl_result.get('raw_content', article_crawl_result.get('content', '')),
                                article_url
                            )

                            # Create enriched result
                            enriched_result = {
                                'title': article.get('title', ''),
                                'url': article_url,
                                'source': article.get('source', ''),
                                'snippet': article.get('snippet', ''),
                                'content': article_crawl_result.get('content', ''),
                                'metadata': article_crawl_result.get('metadata', {}),
                                'extracted': extracted,
                                'word_count': article_crawl_result.get('word_count', 0),
                                'fetched_at': article_crawl_result.get('fetched_at'),
                                'crawled': True,
                                'from_search_page': True
                            }

                            enriched_results.append(enriched_result)
                            logger.info(f"Successfully crawled article: {article_url[:60]}...")

                        except Exception as e:
                            logger.error(f"Error processing article {article_url}: {e}")
                            continue

                else:
                    # Direct article URL - crawl normally
                    crawl_result = self.crawler.crawl(url)

                    if not crawl_result or not crawl_result.get('success'):
                        logger.warning(f"Failed to crawl {url}: {crawl_result.get('error', 'Unknown error')}")
                        enriched_results.append(result)
                        continue

                    # Extract structured content - pass raw BeautifulSoup for HTML parsing
                    extracted = self.extractor.extract(
                        crawl_result.get('raw_content', crawl_result.get('content', '')),
                        url
                    )

                    # Merge crawled content with search result
                    enriched_result = {
                        **result,
                        'content': crawl_result.get('content', ''),
                        'metadata': crawl_result.get('metadata', {}),
                        'extracted': extracted,
                        'word_count': crawl_result.get('word_count', 0),
                        'fetched_at': crawl_result.get('fetched_at'),
                        'crawled': True,
                        'from_search_page': False
                    }

                    enriched_results.append(enriched_result)
                    logger.info(f"Successfully crawled: {url[:60]}...")

            except Exception as e:
                logger.error(f"Error processing {url}: {e}")
                enriched_results.append(result)

        logger.info(f"Processed {len(enriched_results)} results")
        return enriched_results

    def score_and_rank(
        self,
        query: str,
        results: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Score and rank search results based on quality metrics

        Args:
            query: Original search query
            results: List of search results
            top_k: Number of top results to return

        Returns:
            Ranked list of results with scores
        """
        if not self.scorer:
            logger.warning("Scorer not initialized, returning unranked results")
            return results[:top_k]

        logger.info(f"Scoring and ranking {len(results)} results...")

        ranked_results = self.scorer.score_and_rank_results(
            query=query,
            results=results,
            top_k=top_k
        )

        logger.info(f"Ranked top {len(ranked_results)} results")
        return ranked_results

    def search(
        self,
        query: str,
        max_results: int = 5,
        enable_crawling: bool = None,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Perform complete web search with crawling, extraction, and ranking

        Args:
            query: Search query
            max_results: Maximum number of URLs to fetch from search
            enable_crawling: Override crawling setting for this search
            top_k: Number of top ranked results to return

        Returns:
            List of ranked search results with extracted content
        """
        if not self._initialized:
            self.initialize()

        logger.info(f"Starting web search for: {query[:50]}...")

        # Step 1: Get search results (URLs)
        if self.search_engine == "duckduckgo":
            search_results = self.duckduckgo_search(query, max_results)
        elif self.search_engine == "google":
            search_results = self.google_search(query, max_results)
        elif self.search_engine == "bing":
            search_results = self.bing_search(query, max_results)
        else:
            logger.error(f"Unknown search engine: {self.search_engine}")
            return []

        if not search_results:
            logger.warning("No search results found")
            return []

        # Step 2: Crawl and extract content (if enabled)
        crawl_enabled = enable_crawling if enable_crawling is not None else self.enable_crawling
        if crawl_enabled:
            enriched_results = self.crawl_and_extract(search_results)
        else:
            enriched_results = search_results

        # Step 3: Score and rank results
        ranked_results = self.score_and_rank(query, enriched_results, top_k)

        # Step 4: Add metadata
        for result in ranked_results:
            result['query'] = query
            result['timestamp'] = datetime.now().isoformat()
            if 'word_count' not in result:
                result['word_count'] = count_words(result.get('snippet', ''))

        logger.info(f"Search complete: returning {len(ranked_results)} ranked results")
        return ranked_results

    def format_search_results(self, results: List[Dict[str, Any]]) -> str:
        """
        Format search results for display or LLM context

        Args:
            results: List of search results

        Returns:
            Formatted string
        """
        if not results:
            return "No search results found."

        formatted_parts = []
        for i, result in enumerate(results, 1):
            scores = result.get('scores', {})
            extracted = result.get('extracted', {})

            formatted_parts.append(f"""
[Search Result {i}]
Title: {result.get('title', 'N/A')}
Source: {result.get('source', 'N/A')}
URL: {result.get('url', 'N/A')}

Relevance Score: {scores.get('relevance', 'N/A')}
Authority Score: {scores.get('authority', 'N/A')}
Combined Score: {scores.get('combined', 'N/A')}

Summary: {extracted.get('summary', result.get('snippet', 'N/A'))}

Symptoms: {', '.join(extracted.get('symptoms', [])) if extracted.get('symptoms') else 'N/A'}
Causes: {', '.join(extracted.get('causes', [])) if extracted.get('causes') else 'N/A'}
Treatment: {', '.join(extracted.get('treatment', [])) if extracted.get('treatment') else 'N/A'}
---
""")

        return "\n".join(formatted_parts)

    def extract_medical_info(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Extract medical information from search results

        Args:
            results: List of search results

        Returns:
            List of medical information snippets
        """
        medical_info = []

        for result in results:
            extracted = result.get('extracted', {})

            # Check if result has medical content
            has_medical_content = (
                extracted.get('symptoms') or
                extracted.get('causes') or
                extracted.get('treatment') or
                result.get('type') == 'medical_authority'
            )

            if has_medical_content:
                medical_info.append({
                    'title': result.get('title', ''),
                    'url': result.get('url', ''),
                    'source': result.get('source', ''),
                    'summary': extracted.get('summary', result.get('snippet', '')),
                    'symptoms': extracted.get('symptoms', []),
                    'causes': extracted.get('causes', []),
                    'treatment': extracted.get('treatment', []),
                    'relevance_score': result.get('scores', {}).get('relevance', 0),
                    'authority_score': result.get('scores', {}).get('authority', 0),
                    'is_authoritative': result.get('type') == 'medical_authority'
                })

        # Sort by combined score
        medical_info.sort(
            key=lambda x: (x['authority_score'], x['relevance_score']),
            reverse=True
        )

        return medical_info

    def assess_medical_safety(self, query: str, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Assess medical safety of search results

        Args:
            query: Original query
            results: Search results

        Returns:
            Safety assessment
        """
        query_lower = query.lower()

        # Check if this is a drug-related query
        drug_keywords = [
            'drug', 'medication', 'medicine', 'pill', 'tablet',
            'aspirin', 'ibuprofen', 'warfarin', 'antibiotic',
            'blood thinner', 'anticoagulant', 'interaction'
        ]
        is_drug_query = any(keyword in query_lower for keyword in drug_keywords)

        # Check for safety warnings in results
        safety_warnings = []
        risk_level = 'low'

        warning_keywords = {
            'high': ['dangerous', 'life-threatening', 'severe', 'serious', 'fatal', 'emergency'],
            'medium': ['caution', 'warning', 'risk', 'avoid', 'should not', 'contraindication'],
            'low': ['mild', 'minor', 'generally safe', 'low risk']
        }

        for result in results:
            content = result.get('content', '')
            snippet = result.get('snippet', '')
            extracted = result.get('extracted', {})

            # Check in all text sources
            text_to_check = f"{content} {snippet} {extracted.get('summary', '')}"
            text_lower = text_to_check.lower()

            for level, keywords in warning_keywords.items():
                for keyword in keywords:
                    if keyword in text_lower:
                        if level == 'high' and risk_level != 'high':
                            risk_level = 'high'
                        elif level == 'medium' and risk_level == 'low':
                            risk_level = 'medium'

                        safety_warnings.append({
                            'level': level,
                            'keyword': keyword,
                            'source': result.get('source', 'unknown'),
                            'url': result.get('url', '')
                        })

        return {
            'is_drug_query': is_drug_query,
            'risk_level': risk_level,
            'safety_warnings': safety_warnings[:5],  # Top 5 warnings
            'requires_medical_advice': risk_level in ['high', 'medium'] or is_drug_query,
            'disclaimer': 'Always consult healthcare professionals for medical advice.'
        }

    def __call__(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """
        Alias for search method

        Args:
            query: Search query
            max_results: Maximum number of results

        Returns:
            List of ranked search results
        """
        return self.search(query, max_results)
