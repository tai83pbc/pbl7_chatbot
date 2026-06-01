"""
Agent 3: Refiner Agent
Improves answer clarity, structure, and reduces ambiguity
"""

from typing import List, Dict, Any, Optional
from utils.logging import get_logger
from utils.text_processing import count_words, extract_sentences, normalize_text, extract_medical_keywords # Added extract_medical_keywords
from config import LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, GROQ_API_KEY, EMBEDDING_MODEL, CROSS_ENCODER_MODEL, SPACY_MODEL, DEVICE # Added new configs

import spacy # Import spacy
from sentence_transformers import SentenceTransformer, util # Import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification # For cross-encoder
import torch # For device management
import numpy as np # For cosine similarity

logger = get_logger(__name__)


class RefinerAgent:
    """
    Refiner Agent - Agent 3 in the Agentic RAG system
    Improves answer clarity, structure, and reduces ambiguity
    """

    def __init__(self, model: str = LLM_MODEL, temperature: float = LLM_TEMPERATURE,
                 max_tokens: int = LLM_MAX_TOKENS, api_key: str = GROQ_API_KEY):
        """
        Initialize Refiner Agent

        Args:
            model: LLM model name
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            api_key: API key for LLM service
        """
        self.spacy_nlp = None
        self.embedding_model = None
        self.cross_encoder_model = None
        self.cross_encoder_tokenizer = None
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key
        self.llm_client = None
        self._initialized = False

    def initialize(self) -> None:
        """Initialize the LLM client and models"""
        if self._initialized:
            logger.info("Refiner Agent already initialized")
            return

        logger.info("Initializing Refiner Agent...")

        try:
            # Import here to avoid dependency issues if not installed
            from langchain_groq import ChatGroq

            if not self.api_key:
                logger.warning("No API key provided, using placeholder")
                self.api_key = "placeholder_key"

            self.llm_client = ChatGroq(
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                api_key=self.api_key
            )

            # Load spacy model for keyword extraction
            try:
                self.spacy_nlp = spacy.load(SPACY_MODEL)
                logger.info(f"Loaded spacy model: {SPACY_MODEL}")
            except Exception as e:
                logger.warning(f"Failed to load spacy model {SPACY_MODEL}: {e}")
                self.spacy_nlp = None

            # Load embedding model for semantic similarity
            try:
                logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
                self.embedding_model = SentenceTransformer(EMBEDDING_MODEL, device=DEVICE)
                logger.info("Embedding model loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load embedding model: {e}")
                self.embedding_model = None

            # Load cross-encoder for relevance scoring
            try:
                logger.info(f"Loading cross-encoder: {CROSS_ENCODER_MODEL}")
                self.cross_encoder_tokenizer = AutoTokenizer.from_pretrained(CROSS_ENCODER_MODEL)
                self.cross_encoder_model = AutoModelForSequenceClassification.from_pretrained(CROSS_ENCODER_MODEL)
                if DEVICE == "cuda":
                    self.cross_encoder_model.to(DEVICE)
                logger.info("Cross-encoder loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load cross-encoder: {e}")
                self.cross_encoder_model = None
                self.cross_encoder_tokenizer = None

            self._initialized = True
            logger.info("Refiner Agent initialized successfully")

        except ImportError as e:
            logger.error(f"Failed to import langchain_groq: {e}")
            logger.warning("Refiner Agent will use rule-based refinement")
            self._initialized = True  # Allow initialization to continue with rule-based
        except Exception as e:
            logger.error(f"Failed to initialize Refiner Agent: {e}")
            raise

    def _evaluate_semantic_quality(self, answer: str, retrieved_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Evaluate semantic quality of the answer using keyword extraction, embeddings, and cross-encoder.

        Args:
            answer: Generated answer.
            retrieved_docs: List of retrieved documents (context).

        Returns:
            Dictionary containing semantic quality metrics.
        """
        result = {
            'keyword_overlap_score': 0.0,
            'embedding_similarity_score': 0.0,
            'cross_encoder_relevance_score': 0.0,
            'pos_tag_summary': {}
        }

        # Need at least spacy for keyword extraction and embedding model for similarity
        if not self._initialized:
            logger.warning("Refiner not initialized, skipping semantic quality evaluation.")
            return result

        logger.debug("Performing semantic quality evaluation...")
        doc_contents = [doc.get('content', '') for doc in retrieved_docs]

        if not doc_contents:
            logger.warning("No documents provided for semantic evaluation.")
            return result

        # 1. Keyword Extraction (POS Tagger) - requires spacy
        if self.spacy_nlp:
            try:
                # Ensure answer is a string
                answer_str = str(answer) if answer else ""
                context_str = " ".join(doc_contents) if doc_contents else ""

                if answer_str:
                    answer_keywords = extract_medical_keywords(answer_str, self.spacy_nlp)
                    context_keywords = extract_medical_keywords(context_str, self.spacy_nlp)

                    answer_entities = set(answer_keywords.get('entities', []))
                    context_entities = set(context_keywords.get('entities', []))

                    doc = self.spacy_nlp(answer_str)
                    pos_counts = {}
                    for token in doc:
                        pos_counts[token.pos_] = pos_counts.get(token.pos_, 0) + 1

                    keyword_overlap = len(answer_entities.intersection(context_entities))
                    result['keyword_overlap_score'] = (keyword_overlap / len(answer_entities)) if answer_entities else 0.0
                    result['pos_tag_summary'] = pos_counts
            except Exception as e:
                logger.warning(f"Keyword extraction failed: {e}")
        else:
            logger.warning("spaCy not loaded, skipping keyword extraction.")

        # 2. Embedding & Cosine Similarity - requires embedding model
        if self.embedding_model:
            try:
                answer_embedding = self.embedding_model.encode(answer, convert_to_tensor=True, device=DEVICE)
                context_embeddings = self.embedding_model.encode(doc_contents, convert_to_tensor=True, device=DEVICE)

                if len(context_embeddings) > 0:
                    cosine_scores = util.cos_sim(answer_embedding, context_embeddings).cpu().numpy()
                    result['embedding_similarity_score'] = float(np.mean(cosine_scores))
            except Exception as e:
                logger.warning(f"Embedding similarity calculation failed: {e}")
        else:
            logger.warning("Embedding model not loaded, skipping semantic similarity.")

        # 3. Cross-Encoder Relevance (optional - can be None)
        if self.cross_encoder_model and self.cross_encoder_tokenizer:
            try:
                features = self.cross_encoder_tokenizer([answer, answer] * len(doc_contents),
                                                        [doc for doc in doc_contents for _ in range(2)],
                                                        padding=True, truncation=True, return_tensors="pt")

                features.to(DEVICE)
                self.cross_encoder_model.eval()
                with torch.no_grad():
                    scores = self.cross_encoder_model(**features).logits.squeeze().cpu().numpy()

                scores = scores.reshape(-1, 2)
                relevance_scores_per_doc = scores[:, 0]
                result['cross_encoder_relevance_score'] = float(np.mean(relevance_scores_per_doc))
            except Exception as e:
                logger.warning(f"Cross-encoder relevance calculation failed: {e}")
        else:
            logger.debug("Cross-encoder not loaded, skipping relevance scoring.")

        return result

    def analyze_answer_quality(self, answer: str, retrieved_docs: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Analyze the quality of an answer, including semantic aspects.

        Args:
            answer: Generated answer
            retrieved_docs: List of retrieved documents (optional, for semantic analysis)

        Returns:
            Dictionary containing quality metrics
        """
        word_count = count_words(answer)
        sentences = extract_sentences(answer)

        # Check for common issues
        issues = []

        # Check for vague language
        vague_phrases = ['might', 'could', 'possibly', 'perhaps', 'maybe', 'probably']
        vague_count = sum(1 for phrase in vague_phrases if phrase in answer.lower())
        if vague_count > 2:
            issues.append(f"Contains {vague_count} vague phrases")

        # Check for repetition (allow natural medical term repetition)
        words = answer.lower().split()
        word_freq = {}
        for word in words:
            # Ignore short words, special tokens, and citation markers
            if len(word) > 4 and word not in ['[document', '[source', '---', '***']:
                word_freq[word] = word_freq.get(word, 0) + 1

        # Only flag if same word appears more than 10 times (natural for medical terms)
        repeated_words = [word for word, count in word_freq.items() if count > 10]
        if repeated_words:
            issues.append(f"Contains overused words: {', '.join(repeated_words[:5])}")

        # Check sentence length
        avg_sentence_length = sum(len(s.split()) for s in sentences) / len(sentences) if sentences else 0
        if avg_sentence_length > 30:
            issues.append(f"Sentences are too long (avg: {avg_sentence_length:.1f} words)")

        # Check for source citations
        citation_count = answer.count('[Document')
        if citation_count == 0:
            issues.append("Missing source citations")

        quality_score = 1.0 - (len(issues) * 0.1)  # Simple quality score
        quality_score = max(0.0, quality_score)

        semantic_analysis = {}
        if retrieved_docs:
            semantic_analysis = self._evaluate_semantic_quality(answer, retrieved_docs)

            # Only flag very low semantic scores as issues
            # (these will affect the weighted quality score calculation, not add penalty here)
            if semantic_analysis.get('keyword_overlap_score', 0) < 0.05:
                issues.append("Very low keyword overlap with context")
            if semantic_analysis.get('embedding_similarity_score', 0) < 0.2:
                issues.append("Very low semantic similarity with context")

            # Recalculate quality score based on actual issues only
            quality_score = 1.0 - (len(issues) * 0.1)
            quality_score = max(0.0, quality_score)

        return {
            'word_count': word_count,
            'sentence_count': len(sentences),
            'avg_sentence_length': avg_sentence_length,
            'citation_count': citation_count,
            'vague_phrase_count': vague_count,
            'issues': issues,
            'quality_score': quality_score,
            'semantic_analysis': semantic_analysis
        }

    def create_refinement_prompt(self, original_answer: str, quality_analysis: Dict[str, Any], retrieved_docs: List[Dict[str, Any]]) -> str:
        """
        Create prompt for answer refinement, incorporating semantic analysis.

        Args:
            original_answer: Original generated answer
            quality_analysis: Quality analysis of original answer
            retrieved_docs: List of retrieved documents (context).

        Returns:
            Prompt string for refinement
        """
        issues = quality_analysis.get('issues', [])
        semantic_analysis = quality_analysis.get('semantic_analysis', {})
        doc_contents = [doc.get('content', '') for doc in retrieved_docs]
        combined_context = " ".join(doc_contents)

        semantic_feedback_parts = []
        if semantic_analysis.get('keyword_overlap_score', 0) < 0.2:
            semantic_feedback_parts.append(f"- The answer has low keyword overlap with the provided context (score: {semantic_analysis['keyword_overlap_score']:.2f}). Consider incorporating more key terms from the context.")
        if semantic_analysis.get('embedding_similarity_score', 0) < 0.5:
            semantic_feedback_parts.append(f"- The answer has low overall semantic similarity with the provided context (score: {semantic_analysis['embedding_similarity_score']:.2f}). Ensure the answer deeply reflects the meaning of the context.")
        if semantic_analysis.get('cross_encoder_relevance_score', 0) < 0.3:
            semantic_feedback_parts.append(f"- The answer's relevance to the context is low according to the cross-encoder (score: {semantic_analysis['cross_encoder_relevance_score']:.2f}). Focus on central themes of the context.")

        pos_tag_summary_str = ''.join([f"  - {pos}: {count}" for pos, count in semantic_analysis.get('pos_tag_summary', {}).items()])

        prompt = f"""You are a highly skilled medical editor. Your task is to critically analyze and improve the following medical answer. Focus on clarity, factual accuracy, structure, and most importantly, semantic alignment with the provided context. If the answer is not grounded in the context, you must clearly state it.

## ORIGINAL QUESTION:
{retrieved_docs[0].get('query_analysis', {}).get('original_query', 'N/A')}

## PROVIDED CONTEXT DOCUMENTS (for grounding):
{combined_context}

## ORIGINAL ANSWER:
{original_answer}

## QUALITY ANALYSIS:
### Identified Issues:
{chr(10).join(f'- {issue}' for issue in issues) if issues else '- No major issues identified'}

### Semantic Feedback:
{chr(10).join(semantic_feedback_parts) if semantic_feedback_parts else '- No significant semantic issues detected'}

### POS Tag Distribution in Answer:
{pos_tag_summary_str if pos_tag_summary_str else '- N/A'}

## REFINEMENT GUIDELINES:
1.  **Semantic Grounding (CRITICAL)**: Ensure the answer is factually accurate and deeply grounded in the `PROVIDED CONTEXT DOCUMENTS`. If claims are made that are not supported by the context, either remove them or explicitly state that the information is not found in the context. IMPROVE `keyword_overlap_score`, `embedding_similarity_score`, and `cross_encoder_relevance_score`.
2.  **Clarity and Directness**: Make the answer clearer, more concise, and directly address the `ORIGINAL QUESTION`.
3.  **Structure**: Improve the logical flow and organization, using bullet points or numbered lists where appropriate.
4.  **Ambiguity Reduction**: Eliminate vague language, repetition, and imprecise medical terms.
5.  **Citations**: Maintain accurate inline source citations ([Document N]) for all factual claims. If new information is added, ensure it is sourced or explicitly marked as an assumption.
6.  **Professional Tone**: Use appropriate professional medical terminology. Avoid overly colloquial language.

## REFINED ANSWER:"""

        return prompt

    def refine(self, original_answer: str, retrieved_docs: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Refine the generated answer

        Args:
            original_answer: Original generated answer
            retrieved_docs: List of retrieved documents (optional)

        Returns:
            Dictionary containing refined answer and metadata
        """
        if not self._initialized:
            self.initialize()
            

        logger.info("Refining generated answer...")

        # Analyze original answer quality
        # Pass retrieved_docs for semantic analysis
        quality_analysis = self.analyze_answer_quality(original_answer, retrieved_docs)

        # Try LLM-based refinement first
        refined_answer = None
        refinement_method = "rule_based"

        try:
            if self.llm_client is not None:
                from langchain_core.prompts import ChatPromptTemplate
                from langchain_core.output_parsers import StrOutputParser

                # Create refinement prompt, passing retrieved_docs
                prompt = self.create_refinement_prompt(original_answer, quality_analysis, retrieved_docs)

                # Create prompt template
                prompt_template = ChatPromptTemplate.from_template(prompt)

                # Create chain
                chain = prompt_template | self.llm_client | StrOutputParser()

                # Generate refined response
                refined_answer = chain.invoke({})
                refinement_method = "llm_based"

        except Exception as e:
            logger.warning(f"LLM-based refinement failed: {e}, using rule-based refinement")

        # Fall back to rule-based refinement
        if refined_answer is None:
            refined_answer = self._rule_based_refinement(original_answer, quality_analysis)
            refinement_method = "rule_based"

        # Calculate improvement metrics
        refined_quality = self.analyze_answer_quality(refined_answer, retrieved_docs) # Pass retrieved_docs
        improvement = {
            'quality_score_change': refined_quality['quality_score'] - quality_analysis['quality_score'],
            'word_count_change': refined_quality['word_count'] - quality_analysis['word_count'],
            'sentence_count_change': refined_quality['sentence_count'] - quality_analysis['sentence_count'],
            'citation_count_change': refined_quality['citation_count'] - quality_analysis['citation_count'],
            'issues_resolved': len(quality_analysis['issues']) - len(refined_quality['issues'])
        }

        result = {
            'original_answer': original_answer,
            'refined_answer': refined_answer,
            'refinement_method': refinement_method,
            'original_quality': quality_analysis,
            'refined_quality': refined_quality,
            'improvement': improvement
        }

        logger.info(f"Refined answer using {refinement_method}, quality improvement: {improvement['quality_score_change']:.2f}")
        return result

    

    def _rule_based_refinement(self, original_answer: str, quality_analysis: Dict[str, Any]) -> str:
        """
        Perform rule-based refinement without LLM

        Args:
            original_answer: Original answer
            quality_analysis: Quality analysis

        Returns:
            Refined answer
        """
        refined = original_answer

        # Remove excessive whitespace
        refined = ' '.join(refined.split())

        # Fix common punctuation issues
        refined = refined.replace('..', '.')
        refined = refined.replace(',,', ',')
        refined = refined.replace('  ', ' ')

        # Ensure sentences end with proper punctuation
        sentences = extract_sentences(refined)
        refined_sentences = []

        for sentence in sentences:
            if sentence and not sentence[-1] in '.!?':
                sentence += '.'
            refined_sentences.append(sentence)

        refined = ' '.join(refined_sentences)

        # Add disclaimer if uncertain language detected
        if quality_analysis.get('vague_phrase_count', 0) > 2:
            if not any(disclaimer in refined.lower() for disclaimer in ['note', 'please note', 'important']):
                refined += "\n\nNote: This information is based on the available medical literature and should not replace professional medical advice."

        return refined

    def __call__(self, original_answer: str, retrieved_docs: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Alias for refine method

        Args:
            original_answer: Original generated answer
            retrieved_docs: List of retrieved documents (optional)

        Returns:
            Dictionary containing refined answer
        """
        return self.refine(original_answer, retrieved_docs)