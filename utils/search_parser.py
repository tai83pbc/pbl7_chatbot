"""
Search Results Parser Module
Parses search results pages from medical websites to extract article URLs
"""

from bs4 import BeautifulSoup
from typing import List, Dict, Any, Optional
from urllib.parse import urljoin, urlparse
import logging
import re

logger = logging.getLogger(__name__)


class SearchResultsParser:
    """
    Parses search results pages to extract actual article URLs
    """

    def __init__(self):
        """Initialize search results parser"""
        self.parsers = {
            'mayoclinic.org': self._parse_mayo_clinic,
            'webmd.com': self._parse_webmd,
            'medlineplus.gov': self._parse_medlineplus,
            'drugs.com': self._parse_drugs_com
        }

    def parse(self, html_content: str, url: str) -> List[Dict[str, Any]]:
        """
        Parse search results page to extract article URLs

        Args:
            html_content: HTML content of search results page
            url: URL of the search results page

        Returns:
            List of article URLs with metadata
        """
        try:
            soup = BeautifulSoup(html_content, 'html.parser')
            domain = urlparse(url).netloc.lower()

            # Find matching parser
            parser = None
            for site_domain, site_parser in self.parsers.items():
                if site_domain in domain:
                    parser = site_parser
                    break

            # Use generic parser if no match
            if not parser:
                parser = self._parse_generic

            articles = parser(soup, url)
            logger.info(f"Extracted {len(articles)} article URLs from {domain}")
            return articles

        except Exception as e:
            logger.error(f"Failed to parse search results from {url}: {e}")
            return []

    def _parse_mayo_clinic(self, soup: BeautifulSoup, base_url: str) -> List[Dict[str, Any]]:
        """Parse Mayo Clinic search results"""
        articles = []

        # Mayo Clinic uses <div class="cmp-result"> for search results
        result_items = soup.find_all('div', class_='cmp-result')

        if not result_items:
            # Try alternative selectors
            result_items = soup.find_all('div', class_='search-result')

        for item in result_items[:5]:  # Top 5 results
            try:
                # Find link
                link = item.find('a', href=True)
                if not link:
                    continue

                href = link['href']
                # Make absolute URL
                if not href.startswith('http'):
                    href = urljoin(base_url, href)

                # Skip non-article URLs
                if any(skip in href for skip in ['/search', '/sitemap', '/about']):
                    continue

                # Extract title
                title = link.get_text().strip()
                if not title:
                    title_tag = item.find(['h2', 'h3', 'h4'])
                    if title_tag:
                        title = title_tag.get_text().strip()

                # Extract snippet
                snippet = ''
                snippet_tag = item.find('p', class_='cmp-result__description')
                if not snippet_tag:
                    snippet_tag = item.find('p')
                if snippet_tag:
                    snippet = snippet_tag.get_text().strip()

                articles.append({
                    'url': href,
                    'title': title,
                    'snippet': snippet,
                    'source': 'Mayo Clinic',
                    'type': 'article'
                })

            except Exception as e:
                logger.warning(f"Failed to parse Mayo Clinic result item: {e}")
                continue

        return articles

    def _parse_webmd(self, soup: BeautifulSoup, base_url: str) -> List[Dict[str, Any]]:
        """Parse WebMD search results"""
        articles = []

        # WebMD uses <div class="search-results-doc-container">
        result_items = soup.find_all('div', class_='search-results-doc-container')

        if not result_items:
            # Try alternative selectors
            result_items = soup.find_all('div', class_='search-result')

        for item in result_items[:5]:  # Top 5 results
            try:
                # Find link
                link = item.find('a', class_='search-results-doc-title', href=True)
                if not link:
                    link = item.find('a', href=True)
                if not link:
                    continue

                href = link['href']
                # Make absolute URL
                if not href.startswith('http'):
                    href = urljoin(base_url, href)

                # Skip non-article URLs
                if any(skip in href for skip in ['/search', '/directory', '/sitemap']):
                    continue

                # Extract title
                title = link.get_text().strip()

                # Extract snippet
                snippet = ''
                snippet_tag = item.find('div', class_='search-results-doc-description')
                if not snippet_tag:
                    snippet_tag = item.find('p')
                if snippet_tag:
                    snippet = snippet_tag.get_text().strip()

                articles.append({
                    'url': href,
                    'title': title,
                    'snippet': snippet,
                    'source': 'WebMD',
                    'type': 'article'
                })

            except Exception as e:
                logger.warning(f"Failed to parse WebMD result item: {e}")
                continue

        return articles

    def _parse_medlineplus(self, soup: BeautifulSoup, base_url: str) -> List[Dict[str, Any]]:
        """Parse MedlinePlus search results"""
        articles = []

        # MedlinePlus uses <li class="result">
        result_items = soup.find_all('li', class_='result')

        if not result_items:
            # Try alternative selectors
            result_items = soup.find_all('div', class_='search-result')

        for item in result_items[:5]:  # Top 5 results
            try:
                # Find link
                link = item.find('a', href=True)
                if not link:
                    continue

                href = link['href']
                # Make absolute URL
                if not href.startswith('http'):
                    href = urljoin(base_url, href)

                # Skip non-article URLs
                if any(skip in href for skip in ['/search', '/sitemap']):
                    continue

                # Extract title
                title = link.get_text().strip()

                # Extract snippet
                snippet = ''
                snippet_tag = item.find('p')
                if snippet_tag:
                    snippet = snippet_tag.get_text().strip()

                articles.append({
                    'url': href,
                    'title': title,
                    'snippet': snippet,
                    'source': 'MedlinePlus',
                    'type': 'article'
                })

            except Exception as e:
                logger.warning(f"Failed to parse MedlinePlus result item: {e}")
                continue

        return articles

    def _parse_drugs_com(self, soup: BeautifulSoup, base_url: str) -> List[Dict[str, Any]]:
        """Parse Drugs.com search results"""
        articles = []

        # Drugs.com uses <div class="ddc-search-result">
        result_items = soup.find_all('div', class_='ddc-search-result')

        if not result_items:
            # Try alternative selectors
            result_items = soup.find_all('div', class_='search-result')

        for item in result_items[:5]:  # Top 5 results
            try:
                # Find link
                link = item.find('a', href=True)
                if not link:
                    continue

                href = link['href']
                # Make absolute URL
                if not href.startswith('http'):
                    href = urljoin(base_url, href)

                # Skip non-article URLs
                if any(skip in href for skip in ['/search', '/sitemap']):
                    continue

                # Extract title
                title = link.get_text().strip()

                # Extract snippet
                snippet = ''
                snippet_tag = item.find('p', class_='ddc-search-result-snippet')
                if not snippet_tag:
                    snippet_tag = item.find('p')
                if snippet_tag:
                    snippet = snippet_tag.get_text().strip()

                articles.append({
                    'url': href,
                    'title': title,
                    'snippet': snippet,
                    'source': 'Drugs.com',
                    'type': 'article'
                })

            except Exception as e:
                logger.warning(f"Failed to parse Drugs.com result item: {e}")
                continue

        return articles

    def _parse_generic(self, soup: BeautifulSoup, base_url: str) -> List[Dict[str, Any]]:
        """Generic parser for unknown search result pages"""
        articles = []

        # Try common search result patterns
        selectors = [
            ('div', 'search-result'),
            ('div', 'result'),
            ('li', 'result'),
            ('article', None),
            ('div', 'item')
        ]

        result_items = []
        for tag, class_name in selectors:
            if class_name:
                items = soup.find_all(tag, class_=class_name)
            else:
                items = soup.find_all(tag)

            if items:
                result_items = items
                break

        for item in result_items[:5]:  # Top 5 results
            try:
                # Find link
                link = item.find('a', href=True)
                if not link:
                    continue

                href = link['href']
                # Make absolute URL
                if not href.startswith('http'):
                    href = urljoin(base_url, href)

                # Skip non-article URLs
                if any(skip in href for skip in ['/search', '/sitemap', '/about', '/contact']):
                    continue

                # Extract title
                title = link.get_text().strip()
                if not title:
                    title_tag = item.find(['h2', 'h3', 'h4'])
                    if title_tag:
                        title = title_tag.get_text().strip()

                # Extract snippet
                snippet = ''
                snippet_tag = item.find('p')
                if snippet_tag:
                    snippet = snippet_tag.get_text().strip()

                articles.append({
                    'url': href,
                    'title': title,
                    'snippet': snippet,
                    'source': urlparse(base_url).netloc,
                    'type': 'article'
                })

            except Exception as e:
                logger.warning(f"Failed to parse generic result item: {e}")
                continue

        return articles
