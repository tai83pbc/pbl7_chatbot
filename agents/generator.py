"""
Agent 2: Generator Agent
Generates answers using retrieved context with source citation
"""

from typing import List, Dict, Any, Optional
from utils.logging import get_logger
from utils.text_processing import count_words, extract_sentences
from config import LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS, GROQ_API_KEY

logger = get_logger(__name__)


class GeneratorAgent:
    """
    Generator Agent - Agent 2 in the Agentic RAG system
    Generates answers using retrieved context with proper source citation
    """

    def __init__(self, model: str = LLM_MODEL, temperature: float = LLM_TEMPERATURE,
                 max_tokens: int = LLM_MAX_TOKENS, api_key: str = GROQ_API_KEY):
        """
        Initialize Generator Agent

        Args:
            model: LLM model name
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            api_key: API key for LLM service
        """
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.api_key = api_key
        self.llm_client = None
        self._initialized = False

    def initialize(self) -> None:
        """Initialize the LLM client"""
        if self._initialized:
            logger.info("Generator Agent already initialized")
            return

        logger.info("Initializing Generator Agent...")

        try:
            # Import here to avoid dependency issues if not installed
            from langchain_groq import ChatGroq

            if not self.api_key:
                logger.warning("No API key provided, using placeholder")
                # In production, you'd want to raise an error here
                self.api_key = "placeholder_key"

            self.llm_client = ChatGroq(
                model=self.model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                api_key=self.api_key
            )

            self._initialized = True
            logger.info("Generator Agent initialized successfully")

        except ImportError as e:
            logger.error(f"Failed to import langchain_groq: {e}")
            logger.warning("Generator Agent will use mock responses")
            self._initialized = True  # Allow initialization to continue with mock
        except Exception as e:
            logger.error(f"Failed to initialize Generator Agent: {e}")
            raise

    def format_context(self, retrieved_docs: List[Dict[str, Any]]) -> str:
        """
        Format retrieved documents into context string

        Args:
            retrieved_docs: List of retrieved documents

        Returns:
            Formatted context string
        """
        if not retrieved_docs:
            return "No relevant documents found."

        context_parts = []
        for i, doc in enumerate(retrieved_docs, 1):
            content = doc.get('content', '')
            metadata = doc.get('metadata', {})

            # Extract source information
            source = metadata.get('source', f"Document {i}")
            doc_type = metadata.get('type', 'unknown')

            context_part = f"""
[Document {i}]
Source: {source}
Type: {doc_type}
Content: {content}
---
"""
            context_parts.append(context_part)

        return "\n".join(context_parts)

    def create_prompt(self, query: str, context: str) -> str:
        """
        Create prompt for LLM

        Args:
            query: User query
            context: Formatted context

        Returns:
            Prompt string
        """
        prompt = f"""You are a professional medical assistant. Answer the question based ONLY on the following context.

## CRITICAL RULES:
1. Answer DIRECTLY in the first sentence.
2. SYNTHESIZE information from ALL relevant documents, not just the first one.
3. If multiple documents provide different information, LIST THEM ALL with proper citations.
4. Use bullet points for listing multiple items.
5. Cite sources for EACH claim using [Document N] format.
6. If the information is not in the context, say "I don't have enough information in the knowledge base."
7. Do not attempt to make up an answer or hallucinate information.

## OUTPUT STRUCTURE:
- First sentence: Direct answer summarizing the main point
- Then: Bullet-point list of specific information with details and sources
- Finally: Brief note if applicable (e.g., timeline, severity)

## CONTEXT DOCUMENTS:
{context}

## QUESTION:
{query}

## ANSWER (cite sources inline as [Document N]):"""

        return prompt

    def generate(self, query: str, retrieved_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Generate answer using retrieved context

        Args:
            query: User query
            retrieved_docs: List of retrieved documents

        Returns:
            Dictionary containing generated answer and metadata
        """
        if not self._initialized:
            self.initialize()

        logger.info(f"Generating answer for query: {query[:50]}...")

        # Format context
        context = self.format_context(retrieved_docs)

        # Create prompt
        prompt = self.create_prompt(query, context)

        # Generate answer
        try:
            if self.llm_client is not None:
                from langchain_core.prompts import ChatPromptTemplate
                from langchain_core.output_parsers import StrOutputParser

                # Create prompt template
                prompt_template = ChatPromptTemplate.from_template(prompt)

                # Create chain
                chain = prompt_template | self.llm_client | StrOutputParser()

                # Generate response
                answer = chain.invoke({"context": context, "question": query})
            else:
                # Mock response for testing without API
                answer = self._generate_mock_answer(query, retrieved_docs)

        except Exception as e:
            logger.error(f"Failed to generate answer: {e}")
            answer = f"Error generating answer: {str(e)}"

        # Calculate basic metrics
        word_count = count_words(answer)
        sentence_count = len(extract_sentences(answer))

        result = {
            'answer': answer,
            'query': query,
            'context': context,
            'retrieved_docs_count': len(retrieved_docs),
            'word_count': word_count,
            'sentence_count': sentence_count,
            'sources_used': [
                {
                    'source': doc.get('metadata', {}).get('source') or
                             f"Medical {doc.get('metadata', {}).get('type', 'Document').capitalize()} #{doc.get('metadata', {}).get('id', i+1)}",
                    'doc_type': doc.get('metadata', {}).get('type', 'unknown'),
                    'score': doc.get('score', 0.0),
                    'content_preview': doc.get('content', '')[:100] + '...' if len(doc.get('content', '')) > 100 else doc.get('content', ''),
                    'doc_id': doc.get('metadata', {}).get('id', i+1),
                    'url': doc.get('metadata', {}).get('url', '') or doc.get('url', ''),
                    'type': doc.get('metadata', {}).get('type', 'unknown'),
                }
                for i, doc in enumerate(retrieved_docs)
            ]
        }

        logger.info(f"Generated answer with {word_count} words")
        return result

    def _generate_mock_answer(self, query: str, retrieved_docs: List[Dict[str, Any]]) -> str:
        """
        Generate mock answer for testing without LLM

        Args:
            query: User query
            retrieved_docs: List of retrieved documents

        Returns:
            Mock answer string
        """
        if not retrieved_docs:
            return "I don't have enough information in the knowledge base to answer this question."

        # Simple mock answer based on retrieved documents
        answer_parts = [f"Based on the retrieved documents, here's what I found about: {query}"]

        for i, doc in enumerate(retrieved_docs[:3], 1):
            content = doc.get('content', '')
            source = doc.get('metadata', {}).get('source', f'Document {i}')

            # Take first 200 characters as summary
            summary = content[:200] + "..." if len(content) > 200 else content
            answer_parts.append(f"- {summary} [Document {i}]")

        return "\n".join(answer_parts)

    def __call__(self, query: str, retrieved_docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Alias for generate method

        Args:
            query: User query
            retrieved_docs: List of retrieved documents

        Returns:
            Dictionary containing generated answer
        """
        return self.generate(query, retrieved_docs)