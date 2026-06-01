"""
Web Crawler Module for Medical RAG System
Handles HTTP requests, HTML parsing, and content cleaning
"""

import requests
from bs4 import BeautifulSoup
from typing import Dict, List, Optional, Any
import time
import logging
import random
from urllib.parse import urlparse, urljoin
from datetime import datetime
import re

logger = logging.getLogger(__name__)

# Rotating user agents to avoid bot detection
USER_AGENTS = [
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.5 Safari/605.1.15',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:127.0) Gecko/20100101 Firefox/127.0',
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:128.0) Gecko/20100101 Firefox/128.0',
    'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36 Edg/126.0.0.0',
]


class WebCrawler:
    """
    Web crawler for fetching and cleaning medical website content
    """

    def __init__(
        self,
        timeout: int = 15,
        max_retries: int = 4,
        delay_between_requests: float = 2.0,
        user_agent: str = None
    ):
        """
        Initialize web crawler

        Args:
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
            delay_between_requests: Delay between requests in seconds
            user_agent: Custom user agent string
        """
        self.timeout = timeout
        self.max_retries = max_retries
        self.delay_between_requests = delay_between_requests
        self.last_request_time = 0
        self._session = None
        self._domain_last_accessed = {}

    def _get_random_headers(self, url: str = None) -> Dict[str, str]:
        """Generate browser-like headers with random values"""
        return {
            'User-Agent': random.choice(USER_AGENTS),
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7',
            'Accept-Language': 'en-US,en;q=0.9',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'Sec-Fetch-Dest': 'document',
            'Sec-Fetch-Mode': 'navigate',
            'Sec-Fetch-Site': 'none',
            'Sec-Fetch-User': '?1',
            'Cache-Control': 'max-age=0',
            'DNT': '1',
        }

    def _get_session(self):
        """Get or create a persistent session with cookies"""
        if self._session is None:
            self._session = requests.Session()
            self._session.headers.update(self._get_random_headers())
        return self._session

    def _domain_rate_limit(self, url: str):
        """Apply rate limiting per domain"""
        parsed = urlparse(url)
        domain = parsed.netloc

        now = time.time()
        if domain in self._domain_last_accessed:
            elapsed = now - self._domain_last_accessed[domain]
            if elapsed < self.delay_between_requests:
                time.sleep(self.delay_between_requests - elapsed)

        self._domain_last_accessed[domain] = time.time()

    def fetch_url(self, url: str) -> Optional[Dict[str, Any]]:
        """
        Fetch content from URL with retry logic and anti-bot evasion

        Args:
            url: URL to fetch

        Returns:
            Dictionary with status, content, and metadata, or None if failed
        """
        self._domain_rate_limit(url)
        session = self._get_session()

        for attempt in range(self.max_retries):
            try:
                logger.info(f"Fetching URL (attempt {attempt + 1}/{self.max_retries}): {url}")

                headers = self._get_random_headers(url)
                if attempt > 0:
                    headers['Accept'] = 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8'

                response = session.get(
                    url,
                    timeout=self.timeout,
                    allow_redirects=True,
                    headers=headers
                )

                if response.status_code == 200:
                    return {
                        'success': True,
                        'url': response.url,
                        'original_url': url,
                        'status_code': response.status_code,
                        'content': response.text,
                        'content_type': response.headers.get('Content-Type', ''),
                        'fetched_at': datetime.now().isoformat(),
                        'encoding': response.encoding
                    }
                elif response.status_code == 403:
                    logger.warning(f"Access forbidden (403) for {url} - trying with different fingerprint")
                    session.headers.update(self._get_random_headers(url))
                    time.sleep(3 + random.uniform(0, 2))
                    continue
                elif response.status_code == 429:
                    wait_time = min(2 ** attempt + random.uniform(0, 3), 60)
                    logger.warning(f"Rate limited (429), waiting {wait_time:.1f}s before retry")
                    time.sleep(wait_time)
                    continue
                else:
                    logger.warning(f"HTTP {response.status_code} for {url}")
                    if attempt == self.max_retries - 1:
                        return {
                            'success': False,
                            'url': url,
                            'status_code': response.status_code,
                            'error': f'HTTP {response.status_code}'
                        }

            except requests.exceptions.Timeout:
                logger.warning(f"Timeout fetching {url} (attempt {attempt + 1})")
                if attempt == self.max_retries - 1:
                    return {
                        'success': False,
                        'url': url,
                        'error': 'Timeout'
                    }

            except requests.exceptions.RequestException as e:
                logger.error(f"Request error for {url}: {e}")
                if attempt == self.max_retries - 1:
                    return {
                        'success': False,
                        'url': url,
                        'error': str(e)
                    }

            if attempt < self.max_retries - 1:
                sleep_time = 2 ** attempt + random.uniform(0.5, 2)
                time.sleep(sleep_time)

        return None

    def parse_html(self, html_content: str) -> Optional[BeautifulSoup]:
        """
        Parse HTML content using BeautifulSoup

        Args:
            html_content: Raw HTML string

        Returns:
            BeautifulSoup object or None if parsing failed
        """
        try:
            return BeautifulSoup(html_content, 'html.parser')
        except Exception as e:
            logger.error(f"Failed to parse HTML: {e}")
            return None

    def clean_html(self, soup: BeautifulSoup) -> BeautifulSoup:
        """
        Remove unwanted elements from HTML (nav, ads, footer, scripts, etc.)

        Args:
            soup: BeautifulSoup object

        Returns:
            Cleaned BeautifulSoup object
        """
        for element in soup(['script', 'style', 'noscript', 'iframe']):
            element.decompose()

        unwanted_selectors = [
            'nav', 'header', 'footer', 'aside',
            '.navigation', '.nav', '.menu', '.sidebar',
            '.advertisement', '.ad', '.ads', '.banner',
            '.social-share', '.share-buttons', '.comments',
            '.related-articles', '.recommended',
            '#header', '#footer', '#nav', '#sidebar',
            '.cookie-notice', '.popup', '.modal',
            '[role="navigation"]', '[role="banner"]', '[role="complementary"]'
        ]

        for selector in unwanted_selectors:
            for element in soup.select(selector):
                element.decompose()

        return soup

    def extract_text(self, soup: BeautifulSoup) -> str:
        """
        Extract clean text from HTML

        Args:
            soup: BeautifulSoup object

        Returns:
            Cleaned text content
        """
        text = soup.get_text(separator=' ', strip=True)
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'\n\s*\n', '\n\n', text)

        return text.strip()

    def extract_metadata(self, soup: BeautifulSoup, url: str) -> Dict[str, Any]:
        """
        Extract metadata from HTML (title, description, etc.)

        Args:
            soup: BeautifulSoup object
            url: Page URL

        Returns:
            Dictionary of metadata
        """
        metadata = {
            'url': url,
            'domain': urlparse(url).netloc
        }

        title_tag = soup.find('title')
        if title_tag:
            metadata['title'] = title_tag.get_text().strip()

        if not metadata.get('title'):
            h1_tag = soup.find('h1')
            if h1_tag:
                metadata['title'] = h1_tag.get_text().strip()

        meta_desc = soup.find('meta', attrs={'name': 'description'})
        if meta_desc and meta_desc.get('content'):
            metadata['description'] = meta_desc['content'].strip()

        og_title = soup.find('meta', property='og:title')
        if og_title and og_title.get('content'):
            metadata['og_title'] = og_title['content'].strip()

        og_desc = soup.find('meta', property='og:description')
        if og_desc and og_desc.get('content'):
            metadata['og_description'] = og_desc['content'].strip()

        author_meta = soup.find('meta', attrs={'name': 'author'})
        if author_meta and author_meta.get('content'):
            metadata['author'] = author_meta['content'].strip()

        date_meta = soup.find('meta', property='article:published_time')
        if date_meta and date_meta.get('content'):
            metadata['published_date'] = date_meta['content'].strip()

        modified_meta = soup.find('meta', property='article:modified_time')
        if modified_meta and modified_meta.get('content'):
            metadata['modified_date'] = modified_meta['content'].strip()

        return metadata

    def crawl(self, url: str) -> Optional[Dict[str, Any]]:
        """
        Crawl a URL and return cleaned content with metadata

        Args:
            url: URL to crawl

        Returns:
            Dictionary with content and metadata, or None if failed
        """
        fetch_result = self.fetch_url(url)
        if not fetch_result or not fetch_result.get('success'):
            return fetch_result

        soup = self.parse_html(fetch_result['content'])
        if not soup:
            return {
                'success': False,
                'url': url,
                'error': 'Failed to parse HTML'
            }

        # Keep raw soup for content extraction (before cleaning)
        raw_soup_for_extraction = BeautifulSoup(fetch_result['content'], 'html.parser')

        # Extract metadata from original soup
        metadata = self.extract_metadata(soup, fetch_result['url'])

        # Clean for text output
        cleaned_soup = self.clean_html(soup)
        text_content = self.extract_text(cleaned_soup)

        return {
            'success': True,
            'url': fetch_result['url'],
            'original_url': url,
            'content': text_content,
            'raw_content': raw_soup_for_extraction,  # For content extraction
            'metadata': metadata,
            'fetched_at': fetch_result['fetched_at'],
            'word_count': len(text_content.split())
        }

    def crawl_multiple(self, urls: List[str]) -> List[Dict[str, Any]]:
        """
        Crawl multiple URLs

        Args:
            urls: List of URLs to crawl

        Returns:
            List of crawl results
        """
        results = []
        for url in urls:
            result = self.crawl(url)
            if result:
                results.append(result)
        return results