"""
KPI metrics for evaluating RAG system performance
Rule-based and NLP-based evaluation (no LLM)
"""

from typing import Dict, List, Any
import re
from collections import Counter
from utils.logging import get_logger
from utils.text_processing import count_words, extract_sentences
from config import HALLUCINATION_PATTERNS

logger = get_logger(__name__)


class KPIMetrics:
    """
    KPI metrics for evaluating RAG system without using LLM
    Implements rule-based and NLP-based evaluation
    """

    def __init__(self):
        """Initialize KPI metrics calculator"""
        self.patterns = HALLUCINATION_PATTERNS

    def calculate_fcd(self, text: str) -> float:
        """
        Calculate Factual Claim Density (FCD)
        Count factual-style claims per 100 words

        Args:
            text: Input text

        Returns:
            FCD score (claims per 100 words)
        """
        word_count = count_words(text)
        if word_count == 0:
            return 0.0

        # Detect factual claims using patterns
        factual_patterns = [
            r'\b(is|are|was|were|has been|have been)\s+(a|an|the)?\s*\w+',
            r'\b(can|could|will|would|should|may|might)\s+(cause|lead to|result in)',
            r'\b(studies|research|data|evidence)\s+(show|indicate|suggest|demonstrate)',
            r'\b(according to|based on|per)\s+\w+',
            r'\b(typically|usually|generally|normally|commonly)\s+\w+',
        ]

        factual_claims = 0
        for pattern in factual_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            factual_claims += len(matches)

        # Normalize per 100 words
        fcd = (factual_claims / word_count) * 100
        return fcd

    def calculate_fgr(self, text: str) -> float:
        """
        Calculate Factual Grounding References (FGR)
        Detect phrases that indicate factual grounding

        Args:
            text: Input text

        Returns:
            FGR score (references per 100 words)
        """
        word_count = count_words(text)
        if word_count == 0:
            return 0.0

        text_lower = text.lower()
        grounding_count = 0

        # Count factual grounding phrases
        for phrase in self.patterns['factual_grounding']:
            grounding_count += text_lower.count(phrase)

        # Normalize per 100 words
        fgr = (grounding_count / word_count) * 100
        return fgr

    def calculate_fdf(self, text: str) -> float:
        """
        Calculate Fictional Disclaimer Frequency (FDF)
        Detect phrases that indicate fictional content

        Args:
            text: Input text

        Returns:
            FDF score (disclaimers per 100 words)
        """
        word_count = count_words(text)
        if word_count == 0:
            return 0.0

        text_lower = text.lower()
        disclaimer_count = 0

        # Count fictional disclaimer phrases
        for phrase in self.patterns['fictional_disclaimer']:
            disclaimer_count += text_lower.count(phrase)

        # Normalize per 100 words
        fdf = (disclaimer_count / word_count) * 100
        return fdf

    def calculate_ecs(self, text: str) -> float:
        """
        Calculate Explicit Contextualization Score (ECS)
        Detect phrases that indicate explicit contextualization

        Args:
            text: Input text

        Returns:
            ECS score (contextualizations per 100 words)
        """
        word_count = count_words(text)
        if word_count == 0:
            return 0.0

        text_lower = text.lower()
        contextualization_count = 0

        # Count explicit contextualization phrases
        for phrase in self.patterns['explicit_contextualization']:
            contextualization_count += text_lower.count(phrase)

        # Normalize per 100 words
        ecs = (contextualization_count / word_count) * 100
        return ecs

    def calculate_clarity_score(self, text: str) -> float:
        """
        Calculate clarity score based on text structure
        Higher score indicates clearer, more structured text

        Args:
            text: Input text

        Returns:
            Clarity score (0-1)
        """
        if not text or not text.strip():
            return 0.0

        sentences = extract_sentences(text)
        if not sentences:
            return 0.0

        # Factors for clarity
        factors = {
            'sentence_length': 0.3,
            'sentence_variation': 0.2,
            'punctuation_balance': 0.2,
            'structure_markers': 0.3
        }

        scores = {}

        # 1. Sentence length (ideal: 15-25 words)
        avg_sentence_length = sum(len(s.split()) for s in sentences) / len(sentences)
        if 15 <= avg_sentence_length <= 25:
            scores['sentence_length'] = 1.0
        elif 10 <= avg_sentence_length <= 30:
            scores['sentence_length'] = 0.8
        elif 5 <= avg_sentence_length <= 35:
            scores['sentence_length'] = 0.6
        else:
            scores['sentence_length'] = 0.4

        # 2. Sentence length variation
        sentence_lengths = [len(s.split()) for s in sentences]
        if len(sentence_lengths) > 1:
            length_std = (sum((x - avg_sentence_length) ** 2 for x in sentence_lengths) / len(sentence_lengths)) ** 0.5
            variation_score = min(1.0, length_std / 10.0)  # Normalize
            scores['sentence_variation'] = variation_score
        else:
            scores['sentence_variation'] = 0.5

        # 3. Punctuation balance
        punctuation_marks = ['.', ',', ';', ':', '!', '?']
        total_punctuation = sum(text.count(mark) for mark in punctuation_marks)
        word_count = count_words(text)
        if word_count > 0:
            punctuation_ratio = total_punctuation / word_count
            if 0.1 <= punctuation_ratio <= 0.2:
                scores['punctuation_balance'] = 1.0
            elif 0.05 <= punctuation_ratio <= 0.3:
                scores['punctuation_balance'] = 0.8
            else:
                scores['punctuation_balance'] = 0.6
        else:
            scores['punctuation_balance'] = 0.0

        # 4. Structure markers (bullet points, numbering, etc.)
        structure_patterns = [
            r'^\s*[-*•]\s+',  # Bullet points
            r'^\s*\d+\.\s+',  # Numbered lists
            r'^\s*[A-Z]\.\s+',  # Lettered lists
            r'\n\n',  # Paragraph breaks
        ]
        structure_count = sum(len(re.findall(pattern, text, re.MULTILINE)) for pattern in structure_patterns)
        structure_score = min(1.0, structure_count / max(1, len(sentences) * 0.3))
        scores['structure_markers'] = structure_score

        # Calculate weighted average
        clarity_score = sum(factors[k] * scores[k] for k in factors)
        return clarity_score

    def calculate_source_citation_score(self, text: str, expected_sources: int) -> float:
        """
        Calculate source citation score
        Measures how well sources are cited in the text

        Args:
            text: Input text
            expected_sources: Number of sources that should be cited

        Returns:
            Citation score (0-1)
        """
        if expected_sources == 0:
            return 1.0

        # Detect citation patterns
        citation_patterns = [
            r'\[doc\s*\d+\]',  # [Doc 1], [doc 2], etc.
            r'\[source\s*\d+\]',  # [Source 1], etc.
            r'\[\d+\]',  # [1], [2], etc.
            r'\(source\s*\d+\)',  # (source 1), etc.
        ]

        citation_count = 0
        for pattern in citation_patterns:
            citation_count += len(re.findall(pattern, text, re.IGNORECASE))

        # Calculate score
        citation_score = min(1.0, citation_count / expected_sources)
        return citation_score

    def calculate_all_metrics(self, text: str, expected_sources: int = 0) -> Dict[str, float]:
        """
        Calculate all KPI metrics for a given text

        Args:
            text: Input text
            expected_sources: Number of expected source citations

        Returns:
            Dictionary containing all metrics
        """
        metrics = {
            'fcd': self.calculate_fcd(text),
            'fgr': self.calculate_fgr(text),
            'fdf': self.calculate_fdf(text),
            'ecs': self.calculate_ecs(text),
            'clarity_score': self.calculate_clarity_score(text),
            'citation_score': self.calculate_source_citation_score(text, expected_sources),
            'word_count': count_words(text),
            'sentence_count': len(extract_sentences(text))
        }

        logger.debug(f"Calculated metrics: {metrics}")
        return metrics

    def compare_metrics(self, metrics_before: Dict[str, float], metrics_after: Dict[str, float]) -> Dict[str, Any]:
        """
        Compare metrics before and after refinement

        Args:
            metrics_before: Metrics before refinement
            metrics_after: Metrics after refinement

        Returns:
            Dictionary containing comparison results
        """
        comparison = {}

        for key in metrics_before:
            if key in metrics_after:
                before_val = metrics_before[key]
                after_val = metrics_after[key]
                change = after_val - before_val
                percent_change = (change / before_val * 100) if before_val != 0 else 0

                comparison[key] = {
                    'before': before_val,
                    'after': after_val,
                    'change': change,
                    'percent_change': percent_change
                }

        return comparison