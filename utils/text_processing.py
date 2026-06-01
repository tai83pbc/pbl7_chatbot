"""
Text processing utilities for Agentic RAG System
"""

import re
import hashlib
from typing import List, Dict, Set, Tuple
from config import (
    TOPIC_RULES, MEDICAL_NOUN_WHITELIST, MEDICAL_ADJ_WHITELIST, MEDICAL_SUFFIXES
)

def detect_topics(text: str, max_topics: int = 3) -> List[str]:
    """
    Detect medical topics in text using keyword matching

    Args:
        text: Input text
        max_topics: Maximum number of topics to return

    Returns:
        List of detected topics
    """
    t = text.lower()
    scores = {}

    for topic, keywords in TOPIC_RULES.items():
        count = sum(1 for k in keywords if k in t)
        if count > 0:
            scores[topic] = count

    if not scores:
        return ["general"]

    return [t for t, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:max_topics]]

def is_medical_by_suffix(word: str) -> bool:
    """
    Check if a word has medical suffix

    Args:
        word: Word to check

    Returns:
        True if word has medical suffix
    """
    return len(word) > 5 and any(word.endswith(s) for s in MEDICAL_SUFFIXES)

def extract_medical_keywords(text: str, nlp_model: Any = None) -> Dict[str, List[str]]:
    """
    Extract medical keywords from text using spaCy for POS tagging and NER.
    Falls back to simple pattern matching if nlp_model is not provided.

    Args:
        text: Input text
        nlp_model: spaCy language model (e.g., en_ner_bc5cdr_md)

    Returns:
        Dictionary containing extracted keywords and entities
    """
    text_lower = text.lower()
    words = re.findall(r'\b\w+\b', text_lower)

    nouns = []
    adjectives = []
    entities = []

    if nlp_model:
        # Ensure text is a string
        text_str = str(text) if text else ""
        if not text_str:
            return {'nouns': nouns, 'adjectives': adjectives, 'entities': entities, 'keyword_string': ''}
        doc = nlp_model(text_str)
        # Extract named entities
        entities.extend([ent.text.lower() for ent in doc.ents])

        # Extract medical nouns and adjectives using POS tags and whitelists
        for token in doc:
            if token.pos_ == "NOUN":
                # Check against whitelist or suffix
                if token.text.lower() in MEDICAL_NOUN_WHITELIST or is_medical_by_suffix(token.text.lower()):
                    nouns.append(token.text.lower())
            elif token.pos_ == "ADJ":
                # Check against whitelist
                if token.text.lower() in MEDICAL_ADJ_WHITELIST:
                    adjectives.append(token.text.lower())
    else:
        # Fallback to simple pattern matching if no nlp_model is provided
        for word in words:
            if len(word) < 3:
                continue

            # Check for medical nouns
            if word in MEDICAL_NOUN_WHITELIST or is_medical_by_suffix(word):
                nouns.append(word)

            # Check for medical adjectives
            if word in MEDICAL_ADJ_WHITELIST:
                adjectives.append(word)

        # Extract potential medical entities (multi-word phrases) - simplified
        medical_phrases = []
        for i in range(len(words) - 1):
            phrase = f"{words[i]} {words[i+1]}"
            if any(word in MEDICAL_NOUN_WHITELIST for word in [words[i], words[i+1]]):
                medical_phrases.append(phrase)
        entities.extend(list(dict.fromkeys(medical_phrases))) # Remove duplicates

    return {
        "nouns": list(dict.fromkeys(nouns)),
        "adjectives": list(dict.fromkeys(adjectives)),
        "entities": list(dict.fromkeys(entities)), # Ensure unique entities
        "keyword_string": " ".join(list(dict.fromkeys(entities + nouns + adjectives)))
    }

def content_hash(doc_content: str) -> str:
    """
    Generate stable hash for document content (first 300 chars)

    Args:
        doc_content: Document content

    Returns:
        MD5 hash string
    """
    return hashlib.md5(doc_content[:300].encode()).hexdigest()

def deduplicate_documents(documents: List) -> List:
    """
    Remove duplicate documents based on content hash

    Args:
        documents: List of documents

    Returns:
        Deduplicated list of documents
    """
    seen = set()
    result = []

    for doc in documents:
        # Handle both string and document objects
        if hasattr(doc, 'page_content'):
            content = doc.page_content
        else:
            content = str(doc)

        h = content_hash(content)
        if h not in seen:
            seen.add(h)
            result.append(doc)

    return result

def normalize_text(text: str) -> str:
    """
    Normalize text by removing extra whitespace and special characters

    Args:
        text: Input text

    Returns:
        Normalized text
    """
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s\.,;:!?-]', '', text)
    return text.strip()

def count_words(text: str) -> int:
    """
    Count words in text

    Args:
        text: Input text

    Returns:
        Word count
    """
    words = re.findall(r'\b\w+\b', text.lower())
    return len(words)

def extract_sentences(text: str) -> List[str]:
    """
    Extract sentences from text

    Args:
        text: Input text

    Returns:
        List of sentences
    """
    # Simple sentence splitting
    sentences = re.split(r'[.!?]+', text)
    return [s.strip() for s in sentences if s.strip()]

def detect_factual_claims(text: str) -> List[str]:
    """
    Detect factual claims in text using pattern matching

    Args:
        text: Input text

    Returns:
        List of factual claim patterns found
    """
    factual_patterns = [
        r'\b(is|are|was|were|has been|have been)\s+(a|an|the)?\s*\w+',
        r'\b(can|could|will|would|should|may|might)\s+(cause|lead to|result in)',
        r'\b(studies|research|data|evidence)\s+(show|indicate|suggest|demonstrate)',
        r'\b(according to|based on|per)\s+\w+',
    ]

    claims = []
    for pattern in factual_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        claims.extend(matches)

    return claims

def detect_hallucination_patterns(text: str) -> Dict[str, int]:
    """
    Detect potential hallucination patterns in text

    Args:
        text: Input text

    Returns:
        Dictionary with pattern counts
    """
    text_lower = text.lower()

    patterns = {
        "uncertain": ["might", "could", "possibly", "perhaps", "maybe", "probably"],
        "speculative": ["suggest", "indicate", "appear", "seem", "likely"],
        "vague": ["some", "many", "several", "various", "certain"],
    }

    counts = {}
    for category, keywords in patterns.items():
        count = sum(1 for kw in keywords if kw in text_lower)
        counts[category] = count

    return counts


def analyze_query_clarity(query: str) -> Dict[str, Any]:
    """
    Analyze query clarity and determine if it needs web search

    Args:
        query: User query

    Returns:
        Dictionary containing clarity analysis
    """
    query_lower = query.lower()
    words = re.findall(r'\b\w+\b', query_lower)

    # Basic metrics
    word_count = len(words)
    char_count = len(query)

    # Check for vague indicators (English and Vietnamese)
    vague_indicators = [
        "something", "anything", "some", "any", "what", "which",
        "how", "why", "can", "could", "would", "should",
        "maybe", "perhaps", "possibly", "might",
        "cái gì", "điều gì", "như thế nào", "tại sao", "có thể",
        "như thế", "thế nào", "gì đó", "cái đó"
    ]

    vague_count = sum(1 for indicator in vague_indicators if indicator in query_lower)

    # Check for specific medical terms
    medical_keywords = extract_medical_keywords(query)
    medical_term_count = len(medical_keywords['entities']) + len(medical_keywords['nouns'])

    # Check for drug names (common medications)
    drug_names = [
        "aspirin", "ibuprofen", "paracetamol", "acetaminophen",
        "warfarin", "coumadin", "heparin", "xarelto", "eliquis",
        "insulin", "metformin", "lisinopril", "atorvastatin",
        "amoxicillin", "azithromycin", "prednisone", "omeprazole"
    ]

    has_drug_names = any(drug in query_lower for drug in drug_names)

    # Check for question words that indicate specificity (English and Vietnamese)
    specific_question_words = [
        "what are", "what is", "how do", "how does", "what causes",
        "what are the symptoms", "how is", "what treatment", "how to treat",
        "có thể", "được không", "như thế nào", "làm thế nào", "tại sao",
        "triệu chứng", "chữa trị", "điều trị", "nguyên nhân", "cách"
    ]

    has_specific_question = any(qw in query_lower for qw in specific_question_words)

    # Check for numbers or measurements (indicates specificity)
    has_numbers = bool(re.search(r'\d+', query))

    # Check for Vietnamese question structure
    has_vietnamese_structure = any(word in query_lower for word in ["có thể", "được không", "không", "à", "ạ"])

    # Calculate clarity score (0-1)
    clarity_score = 0.0

    # Word count contribution (prefer 5-20 words for medical queries)
    if 5 <= word_count <= 20:
        clarity_score += 0.25
    elif word_count > 20:
        clarity_score += 0.15  # Too long might be unclear
    elif word_count >= 3:
        clarity_score += 0.15
    else:
        clarity_score += 0.05  # Too short

    # Medical terms contribution
    if medical_term_count >= 2:
        clarity_score += 0.30
    elif medical_term_count == 1:
        clarity_score += 0.15

    # Drug names contribution (very specific)
    if has_drug_names:
        clarity_score += 0.25

    # Specific question contribution
    if has_specific_question:
        clarity_score += 0.15

    # Vietnamese structure contribution
    if has_vietnamese_structure:
        clarity_score += 0.10

    # Numbers contribution
    if has_numbers:
        clarity_score += 0.05

    # Vague indicators penalty
    clarity_score -= min(vague_count * 0.08, 0.25)

    # Ensure score is between 0 and 1
    clarity_score = max(0.0, min(1.0, clarity_score))

    # Determine if query is clear enough (higher threshold for medical queries)
    is_clear = clarity_score >= 0.5

    # Determine query type
    if has_drug_names and has_specific_question:
        query_type = "drug_interaction"
    elif has_specific_question and medical_term_count >= 1:
        query_type = "specific_medical"
    elif medical_term_count >= 2:
        query_type = "medical_topic"
    elif has_specific_question:
        query_type = "specific_general"
    else:
        query_type = "vague_general"

    return {
        'clarity_score': clarity_score,
        'is_clear': is_clear,
        'query_type': query_type,
        'word_count': word_count,
        'medical_term_count': medical_term_count,
        'has_drug_names': has_drug_names,
        'vague_indicator_count': vague_count,
        'has_specific_question': has_specific_question,
        'has_numbers': has_numbers,
        'has_vietnamese_structure': has_vietnamese_structure,
        'needs_web_search': not is_clear or clarity_score < 0.6
    }


def calculate_retrieval_confidence(retrieved_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Calculate confidence score for retrieval results

    Args:
        retrieved_docs: List of retrieved documents with scores

    Returns:
        Dictionary containing confidence metrics
    """
    if not retrieved_docs:
        return {
            'confidence_score': 0.0,
            'is_confident': False,
            'avg_score': 0.0,
            'max_score': 0.0,
            'doc_count': 0,
            'needs_web_search': True
        }

    # Extract scores
    raw_scores = [doc.get('score', doc.get('rrf_score', 0.0)) for doc in retrieved_docs]

    # Normalize scores to 0-1 range if they're outside this range
    max_raw = max(raw_scores) if raw_scores else 1.0
    min_raw = min(raw_scores) if raw_scores else 0.0

    if max_raw > 1.0:
        # Normalize scores to 0-1 range
        if max_raw != min_raw:
            scores = [(s - min_raw) / (max_raw - min_raw) for s in raw_scores]
        else:
            scores = [1.0] * len(raw_scores)
    else:
        scores = raw_scores

    # Calculate metrics
    avg_score = sum(scores) / len(scores)
    max_score = max(scores)
    doc_count = len(retrieved_docs)

    # Calculate confidence score with more sophisticated criteria
    confidence_score = 0.0

    # Average score contribution (weight 0.4)
    confidence_score += avg_score * 0.4

    # Max score contribution (weight 0.3)
    confidence_score += max_score * 0.3

    # Score consistency - check if scores are relatively consistent (weight 0.2)
    if len(scores) > 1:
        score_std = (sum((s - avg_score) ** 2 for s in scores) / len(scores)) ** 0.5
        consistency_score = max(0.0, 1.0 - score_std)  # Lower std = higher consistency
        confidence_score += consistency_score * 0.2

    # Document count contribution (prefer 3-5 docs) (weight 0.1)
    if 3 <= doc_count <= 5:
        confidence_score += 0.1
    elif doc_count >= 2:
        confidence_score += 0.05

    # Ensure score is between 0 and 1
    confidence_score = max(0.0, min(1.0, confidence_score))

    # Determine if confident (higher threshold for medical queries)
    is_confident = confidence_score >= 0.6

    return {
        'confidence_score': confidence_score,
        'is_confident': is_confident,
        'avg_score': avg_score,
        'max_score': max_score,
        'doc_count': doc_count,
        'raw_scores': raw_scores,  # Include raw scores for debugging
        'normalized_scores': scores,  # Include normalized scores
        'needs_web_search': not is_confident or confidence_score < 0.7
    }


def should_trigger_web_search(query: str, retrieved_docs: List[Dict[str, Any]],
                               use_web_search: bool = True) -> Dict[str, Any]:
    """
    Determine if web search should be triggered based on query and retrieval quality

    Args:
        query: User query
        retrieved_docs: Retrieved documents
        use_web_search: Whether web search is enabled

    Returns:
        Dictionary containing decision and reasoning
    """
    # Analyze query clarity
    query_analysis = analyze_query_clarity(query)

    # Calculate retrieval confidence
    retrieval_confidence = calculate_retrieval_confidence(retrieved_docs)

    # Combined decision
    should_search = False
    reasons = []

    # Always search if query is unclear
    if not query_analysis['is_clear']:
        should_search = True
        reasons.append(f"query_unclear (clarity: {query_analysis['clarity_score']:.2f})")

    # Search if retrieval confidence is low
    if not retrieval_confidence['is_confident']:
        should_search = True
        reasons.append(f"low_confidence (confidence: {retrieval_confidence['confidence_score']:.2f})")

    # Search if too few documents
    if retrieval_confidence['doc_count'] < 2:
        should_search = True
        reasons.append(f"insufficient_docs (count: {retrieval_confidence['doc_count']})")

    # Search if drug interaction query (always better to be safe)
    if query_analysis['query_type'] == "drug_interaction":
        should_search = True
        if not any('drug_interaction' in r for r in reasons):
            reasons.append("drug_interaction_query")

    # Search if explicitly requested and conditions are borderline
    if use_web_search and query_analysis['clarity_score'] < 0.7:
        should_search = True
        if not any('borderline' in r for r in reasons):
            reasons.append(f"borderline_quality (clarity: {query_analysis['clarity_score']:.2f})")

    # Don't search if query is clear and retrieval is confident, EXCEPT for drug interactions
    if (query_analysis['is_clear'] and retrieval_confidence['is_confident'] and
        query_analysis['query_type'] != "drug_interaction"):
        should_search = False
        reasons.append("sufficient_quality")

    return {
        'should_search': should_search,
        'reasons': reasons,
        'query_analysis': query_analysis,
        'retrieval_confidence': retrieval_confidence
    }