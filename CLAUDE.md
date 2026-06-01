# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a medical RAG (Retrieval-Augmented Generation) system for PBL7 that processes medical data from multiple sources and provides intelligent question answering. The system combines hybrid retrieval, medical NLP, and LLM generation to answer medical queries accurately.

## Data Sources

The system processes medical knowledge from three main sources:

- **HealthCareMagicQA**: 100k medical Q&A pairs from HealthCareMagic
- **MedQuAD**: Medical Q&A dataset with structured medical information
- **Medical Textbooks**: 17 medical textbooks covering various disciplines (Anatomy, Biochemistry, Pathology, etc.)
- **Unified Corpus**: Combined dataset with 260k+ chunks

## Technology Stack

- **Vector Search**: FAISS (Facebook AI Similarity Search) for dense embeddings
- **Sparse Retrieval**: BM25 for keyword-based search
- **Embeddings**: BAAI/bge-base-en-v1.5 (sentence-transformers)
- **Reranking**: MedCPT-Cross-Encoder or ms-marco-MiniLM-L-12-v2
- **Medical NLP**: scispaCy (en_ner_bc5cdr_md) for medical entity recognition
- **Orchestration**: LangChain for pipeline management
- **LLM**: Groq API with Llama models (llama-3.1-8b-instant)
- **Evaluation**: RAGAS for system assessment

## Current Architecture

The system implements a sophisticated retrieval pipeline:

1. **Query Analysis**: Topic detection and medical keyword extraction using NER
2. **Hybrid Retrieval**: BM25 (sparse) + FAISS (dense) parallel search
3. **Deduplication**: Content-based hash deduplication
4. **RRF Fusion**: Reciprocal Rank Fusion to combine retrieval results
5. **Cross-Encoder Reranking**: Medical-specific reranking for final ranking
6. **Confidence Gate**: Threshold-based web search fallback
7. **Generation**: LLM-based answer generation with source citation
8. **Evaluation**: MRR, NDCG, Precision metrics for retrieval quality

## Key Components

### Retrieval Pipeline
- **BM25 Retrieval**: Keyword-based search with medical term weighting
- **FAISS Retrieval**: Semantic similarity search using embeddings
- **RRF Fusion**: Combines multiple retrieval lists using reciprocal rank scoring
- **Cross-Encoder**: Medical-specific reranking for result refinement

### Medical NLP
- **Topic Detection**: Classifies queries into medical categories (symptom, cause, treatment, etc.)
- **Keyword Extraction**: Medical entity extraction using scispaCy NER
- **Content Analysis**: Medical noun/adjective whitelisting and suffix detection

### Evaluation System
- **Retrieval Metrics**: MRR@k, NDCG@k, Precision@k
- **Generation Metrics**: Faithfulness, Relevance, Hallucination detection
- **Ground Truth**: 20 labeled questions for system validation

## File Structure

```
Knowlegde Base/
├── HealthCareMagicQA/     # Q&A dataset processing
├── MedQuAD/               # Medical Q&A dataset
├── Textbook/              # Medical textbook data
├── faiss_index_en/       # Vector database indices
├── ground_truth.json      # Evaluation questions
└── unified_medical_corpus.csv  # Combined dataset

Processing Data/          # Data processing notebooks
├── Chunking.ipynb       # Document chunking
├── Embedding.ipynb      # Vector embedding creation
├── Retriever.ipynb      # Retrieval system development
└── Merge3Document.ipynb # Data source integration

extract keyword/          # Advanced retrieval pipeline
└── final/
    ├── vector_db/       # Final vector indices
    └── retireve.ipynb   # Complete retrieval pipeline

Evalation/               # Evaluation results
└── ragas_evaluation_results.csv
```

## Development Commands

### Environment Setup
```bash
# Install core dependencies
pip install langchain langchain-community langchain-huggingface
pip install sentence-transformers faiss-cpu rank_bm25
pip install scispacy
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_ner_bc5cdr_md-0.5.4.tar.gz
pip install ragas langchain-groq
```

### Data Processing
```bash
# Run chunking (from Processing Data/Chunking.ipynb)
# Processes raw medical texts into chunks for embedding

# Run embedding (from Processing Data/Embedding.ipynb)
# Creates FAISS vector database from chunks

# Run retrieval (from Processing Data/Retriever.ipynb)
# Tests hybrid retrieval system
```

### Advanced Pipeline
```bash
# Run complete retrieval pipeline (from extract keyword/final/retireve.ipynb)
# Includes BM25, FAISS, RRF fusion, cross-encoder reranking
```

### Evaluation
```bash
# Run RAGAS evaluation (from Processing Data/Retriever.ipynb)
# Evaluates system using ground truth questions
```

## Important Notes

### Google Colab Dependencies
**CRITICAL**: All notebooks currently contain Google Colab-specific code that must be removed for local development:

- `from google.colab import drive`
- `drive.mount('/content/drive')`
- Hard-coded Google Drive paths like `/content/drive/MyDrive/Kì 8/PBL7/`

These must be replaced with local file paths and proper environment configuration.

### Model Loading
- Embedding model: `BAAI/bge-base-en-v1.5` (requires ~438MB download)
- Cross-encoder: `ncats/MedCPT-Cross-Encoder` (falls back to `ms-marco-MiniLM-L-12-v2`)
- scispaCy model: `en_ner_bc5cdr_md` (medical NER)

### API Keys
- Groq API key is currently hardcoded in notebooks
- Should be moved to environment variables: `GROQ_API_KEY`

### Performance Considerations
- FAISS index loading takes ~12-15 seconds
- BM25 building takes ~30-40 seconds for 260k docs
- Cross-encoder reranking adds ~2-3 seconds per query
- System is optimized for CPU but can use GPU if available

### Medical Domain Specifics
- Topic classification uses medical keyword rules
- Medical entity extraction uses domain-specific whitelists
- Confidence threshold (θ=0.35) triggers web search fallback
- Source prioritization: Textbook > QA > Patient anecdotes

## Common Issues

### Memory Issues
- Large datasets may cause memory issues during embedding
- Consider processing in batches for very large corpora
- FAISS indices can be loaded incrementally

### Model Download Failures
- HuggingFace models may require authentication for some models
- scispaCy models must be downloaded separately
- Cross-encoder fallback is implemented for reliability

### Path Issues
- All paths are currently Windows-style with spaces
- Google Drive paths need conversion to local paths
- Consider using pathlib for cross-platform compatibility

## Future Development

The system is designed for extension into a full Agentic RAG architecture with multiple specialized agents for retrieval, generation, refinement, and evaluation. Current notebooks provide the foundation for this multi-agent system.