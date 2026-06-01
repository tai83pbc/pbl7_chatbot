"""
Content Extractor Module for Medical RAG System
Site-specific extraction for medical websites
"""

from bs4 import BeautifulSoup
from typing import Dict, List, Optional, Any
import re
import logging
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


class BaseExtractor:
    """Base class for content extractors"""

    def extract(self, soup: BeautifulSoup, url: str) -> Dict[str, Any]:
        """
        Extract structured content from HTML

        Args:
            soup: BeautifulSoup object
            url: Page URL

        Returns:
            Dictionary with extracted content
        """
        raise NotImplementedError


class MayoClinicExtractor(BaseExtractor):
    """Extractor for Mayo Clinic website"""

    def extract(self, soup: BeautifulSoup, url: str) -> Dict[str, Any]:
        """Extract content from Mayo Clinic pages with semantic section parsing"""
        result = {
            'source': 'Mayo Clinic',
            'url': url,
            'title': None,
            'summary': None,
            'symptoms': [],
            'causes': [],
            'treatment': [],
            'sections': {}
        }

        # Extract title
        title = soup.find('h1')
        if title:
            result['title'] = title.get_text().strip()

        # Find sections by header text patterns
        section_headers = soup.find_all(['h2', 'h3', 'h4'])
        section_map = {}
        for header in section_headers:
            header_text = header.get_text().strip().lower()
            if header_text:
                section_map[header_text] = header

        # Extract Symptoms section
        symptoms_texts = self._extract_section_content(soup, 'symptoms', section_map)
        result['symptoms'] = symptoms_texts

        # Extract Causes section
        causes_texts = self._extract_section_content(soup, 'causes', section_map)
        result['causes'] = causes_texts

        # Extract Treatment section (may be labeled as "Treatment", "Treatment at Mayo Clinic", etc.)
        treatment_texts = self._extract_section_content(soup, 'treatment', section_map)
        result['treatment'] = treatment_texts

        # Build summary from available content
        available_content = []
        if result['symptoms']:
            available_content.append('Symptoms: ' + ', '.join(result['symptoms'][:5]))
        if result['causes']:
            available_content.append('Causes: ' + ', '.join(result['causes'][:5]))
        if result['treatment']:
            available_content.append('Treatment: ' + ', '.join(result['treatment'][:5]))

        if available_content:
            result['summary'] = ' | '.join(available_content)
        else:
            # Fallback: get all text
            all_text = soup.get_text(separator=' ', strip=True)
            all_text = ' '.join(all_text.split())
            if all_text and len(all_text) > 50:
                result['summary'] = all_text[:500]

        # Fallback: meta description
        if not result['summary']:
            meta_desc = soup.find('meta', attrs={'name': 'description'})
            if meta_desc and meta_desc.get('content'):
                result['summary'] = meta_desc['content'].strip()

        return result

    def _extract_section_content(self, soup: BeautifulSoup, section_type: str, section_map: Dict) -> List[str]:
        """Extract bullet points or content from a section"""
        texts = []

        # Patterns to match section headers
        patterns = {
            'symptoms': ['symptom'],
            'causes': ['cause', 'risk factor'],
            'treatment': ['treatment', 'treatment at mayo clinic']
        }

        target_patterns = patterns.get(section_type, [section_type])

        # Find matching section header
        matched_header = None
        for header_text, header in section_map.items():
            for pattern in target_patterns:
                if pattern in header_text:
                    matched_header = header
                    break
            if matched_header:
                break

        if not matched_header:
            return texts

        # Get content following this header using find_next (works across siblings)
        bullet_count = 0
        max_bullets = 10

        # First try to find ul directly after header
        current = matched_header.find_next('ul')
        if current:
            for li in current.find_all('li', recursive=False):
                text = li.get_text().strip()
                if text and len(text) > 3:
                    texts.append(text)
                    bullet_count += 1
            # Also check nested li
            if not texts:
                for li in current.find_all('li'):
                    text = li.get_text().strip()
                    if text and len(text) > 3:
                        texts.append(text)
                        bullet_count += 1
                        if bullet_count >= max_bullets:
                            break

        # Also look for paragraphs
        if not texts:
            for p in matched_header.find_all_next('p', limit=5):
                text = p.get_text().strip()
                if text and len(text) > 10:
                    texts.append(text)
                    bullet_count += 1
                    if bullet_count >= max_bullets:
                        break

        return texts


class WebMDExtractor(BaseExtractor):
    """Extractor for WebMD website"""

    def extract(self, soup: BeautifulSoup, url: str) -> Dict[str, Any]:
        """Extract content from WebMD pages - ultra-simplified"""
        result = {
            'source': 'WebMD',
            'url': url,
            'title': None,
            'summary': None,
            'symptoms': [],
            'causes': [],
            'treatment': [],
            'sections': {}
        }

        # Extract title
        title = soup.find('h1')
        if title:
            result['title'] = title.get_text().strip()

        # Extract ALL text (most reliable)
        all_text = soup.get_text(separator=' ', strip=True)
        all_text = ' '.join(all_text.split())

        if all_text and len(all_text) > 50:
            result['summary'] = all_text[:500]

        # Fallback: meta description
        if not result['summary']:
            meta_desc = soup.find('meta', attrs={'name': 'description'})
            if meta_desc and meta_desc.get('content'):
                result['summary'] = meta_desc['content'].strip()

        return result


class MedlinePlusExtractor(BaseExtractor):
    """Extractor for MedlinePlus website"""

    def extract(self, soup: BeautifulSoup, url: str) -> Dict[str, Any]:
        """Extract content from MedlinePlus pages - ultra-simplified"""
        result = {
            'source': 'MedlinePlus',
            'url': url,
            'title': None,
            'summary': None,
            'symptoms': [],
            'causes': [],
            'treatment': [],
            'sections': {}
        }

        # Extract title
        title = soup.find('h1')
        if title:
            result['title'] = title.get_text().strip()

        # Extract ALL text (most reliable)
        all_text = soup.get_text(separator=' ', strip=True)
        all_text = ' '.join(all_text.split())

        if all_text and len(all_text) > 50:
            result['summary'] = all_text[:500]

        # Fallback: meta description
        if not result['summary']:
            meta_desc = soup.find('meta', attrs={'name': 'description'})
            if meta_desc and meta_desc.get('content'):
                result['summary'] = meta_desc['content'].strip()

        return result


class DrugsComExtractor(BaseExtractor):
    """Extractor for Drugs.com website"""

    def extract(self, soup: BeautifulSoup, url: str) -> Dict[str, Any]:
        """Extract content from Drugs.com pages - ultra-simplified"""
        result = {
            'source': 'Drugs.com',
            'url': url,
            'title': None,
            'summary': None,
            'symptoms': [],
            'causes': [],
            'treatment': [],
            'sections': {}
        }

        # Extract title
        title = soup.find('h1')
        if title:
            result['title'] = title.get_text().strip()

        # Extract ALL text (most reliable)
        all_text = soup.get_text(separator=' ', strip=True)
        all_text = ' '.join(all_text.split())

        if all_text and len(all_text) > 50:
            result['summary'] = all_text[:500]

        # Fallback: meta description
        if not result['summary']:
            meta_desc = soup.find('meta', attrs={'name': 'description'})
            if meta_desc and meta_desc.get('content'):
                result['summary'] = meta_desc['content'].strip()

        return result


class GenericExtractor(BaseExtractor):
    """Generic fallback extractor for any medical website"""

    def extract(self, soup: BeautifulSoup, url: str) -> Dict[str, Any]:
        """Extract content using generic patterns"""
        result = {
            'source': 'Generic',
            'url': url,
            'title': None,
            'summary': None,
            'symptoms': [],
            'causes': [],
            'treatment': [],
            'sections': {}
        }

        # Extract title
        title = soup.find('h1')
        if title:
            result['title'] = title.get_text().strip()

        # Try to extract semantic sections
        section_headers = soup.find_all(['h2', 'h3', 'h4'])
        section_map = {}
        for header in section_headers:
            header_text = header.get_text().strip().lower()
            if header_text:
                section_map[header_text] = header

        # Extract Symptoms section
        result['symptoms'] = self._extract_section_content(soup, 'symptoms', section_map)
        # Extract Causes section
        result['causes'] = self._extract_section_content(soup, 'causes', section_map)
        # Extract Treatment section
        result['treatment'] = self._extract_section_content(soup, 'treatment', section_map)

        # Build summary from available content
        available_content = []
        if result['symptoms']:
            available_content.append('Symptoms: ' + ', '.join(result['symptoms'][:5]))
        if result['causes']:
            available_content.append('Causes: ' + ', '.join(result['causes'][:5]))
        if result['treatment']:
            available_content.append('Treatment: ' + ', '.join(result['treatment'][:5]))

        if available_content:
            result['summary'] = ' | '.join(available_content)

        # Fallback: get all text
        if not result['summary']:
            all_text = soup.get_text(separator=' ', strip=True)
            all_text = ' '.join(all_text.split())
            if all_text and len(all_text) > 50:
                result['summary'] = all_text[:500]

        # Fallback: use meta description
        if not result['summary']:
            meta_desc = soup.find('meta', attrs={'name': 'description'})
            if meta_desc and meta_desc.get('content'):
                result['summary'] = meta_desc['content'].strip()

        return result

    def _extract_section_content(self, soup: BeautifulSoup, section_type: str, section_map: Dict) -> List[str]:
        """Extract bullet points or content from a section"""
        texts = []
        patterns = {
            'symptoms': ['symptom'],
            'causes': ['cause', 'risk factor'],
            'treatment': ['treatment']
        }
        target_patterns = patterns.get(section_type, [section_type])

        # Find matching header
        matched_header = None
        for header_text, header in section_map.items():
            for pattern in target_patterns:
                if pattern in header_text:
                    matched_header = header
                    break
            if matched_header:
                break

        if not matched_header:
            return texts

        # Get ul content
        current = matched_header.find_next('ul')
        if current:
            for li in current.find_all('li', recursive=False):
                text = li.get_text().strip()
                if text and len(text) > 3:
                    texts.append(text)
            if not texts:
                for li in current.find_all('li'):
                    text = li.get_text().strip()
                    if text and len(text) > 3:
                        texts.append(text)

        # Also look for paragraphs
        if not texts:
            for p in matched_header.find_all_next('p', limit=5):
                text = p.get_text().strip()
                if text and len(text) > 10:
                    texts.append(text)

        return texts


class ContentExtractor:
    """Main content extractor that routes to site-specific extractors"""

    def __init__(self):
        """Initialize content extractor with site-specific extractors"""
        self.extractors = {
            'mayoclinic.org': MayoClinicExtractor(),
            'webmd.com': WebMDExtractor(),
            'medlineplus.gov': MedlinePlusExtractor(),
            'drugs.com': DrugsComExtractor()
        }
        self.generic_extractor = GenericExtractor()

    def extract(self, html_content: str, url: str) -> Dict[str, Any]:
        """
        Extract structured content from HTML

        Args:
            html_content: Raw HTML content (string or BeautifulSoup object)
            url: Page URL

        Returns:
            Dictionary with extracted structured content
        """
        try:
            # Handle both string HTML and BeautifulSoup objects
            if isinstance(html_content, BeautifulSoup):
                soup = html_content
            else:
                soup = BeautifulSoup(html_content, 'html.parser')
            domain = urlparse(url).netloc.lower()

            # Find matching extractor
            extractor = None
            for site_domain, site_extractor in self.extractors.items():
                if site_domain in domain:
                    extractor = site_extractor
                    break

            # Use generic extractor if no match
            if not extractor:
                extractor = self.generic_extractor

            result = extractor.extract(soup, url)
            result['extractor_used'] = extractor.__class__.__name__

            return result

        except Exception as e:
            logger.error(f"Failed to extract content from {url}: {e}")
            return {
                'source': 'Unknown',
                'url': url,
                'error': str(e)
            }
