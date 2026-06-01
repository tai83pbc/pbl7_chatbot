# Web Search System Implementation

## Overview

Complete web search system with real content crawling, extraction, and quality scoring for the Medical RAG system.

## Architecture

### Components

1. **WebCrawler** (`utils/web_crawler.py`)
   - Fetches content from URLs with retry logic
   - Cleans HTML (removes nav, ads, footer, scripts)
   - Extracts metadata (title, description, dates)
   - Rate limiting and error handling

2. **ContentExtractor** (`utils/content_extractor.py`)
   - Site-specific extractors for medical websites:
     - Mayo Clinic
     - WebMD
     - MedlinePlus
     - Drugs.com
   - Generic fallback extractor
   - Structured extraction: title, summary, symptoms, causes, treatment

3. **QualityScorer** (`utils/quality_scorer.py`)
   - Relevance scoring (query-content matching)
   - Authority scoring (source trustworthiness)
   - Freshness scoring (content recency)
   - Combined ranking score

4. **SearchAgent** (`agents/search_agent.py`)
   - Orchestrates search, crawling, extraction, scoring
   - DuckDuckGo search (no API key required)
   - Google/Bing search (requires API keys)
   - Medical safety assessment

## Data Flow

```
Query → Search Engine → URLs → Crawl → Extract → Score → Rank → Return
```

1. **Search**: Get URLs from search engine
2. **Crawl**: Fetch actual content from URLs
3. **Extract**: Parse and structure content
4. **Score**: Calculate quality metrics
5. **Rank**: Sort by combined score
6. **Return**: Structured results for LLM context

## Usage

### Basic Search (No Crawling)

```python
from agents.search_agent import SearchAgent

agent = SearchAgent(enable_crawling=False)
agent.initialize()

results = agent.search("What are the symptoms of diabetes?", max_results=5)
```

### Search with Crawling and Extraction

```python
agent = SearchAgent(enable_crawling=True)
agent.initialize()

results = agent.search(
    query="What causes high blood pressure?",
    max_results=5,
    top_k=3
)

for result in results:
    print(f"Title: {result['title']}")
    print(f"Source: {result['source']}")
    print(f"Relevance: {result['scores']['relevance']}")
    print(f"Authority: {result['scores']['authority']}")
    
    extracted = result['extracted']
    print(f"Symptoms: {extracted['symptoms']}")
    print(f"Causes: {extracted['causes']}")
    print(f"Treatment: {extracted['treatment']}")
```

### Extract Medical Information

```python
results = agent.search("How is asthma treated?", max_results=5)
medical_info = agent.extract_medical_info(results)

for info in medical_info:
    print(f"Source: {info['source']}")
    print(f"Authority Score: {info['authority_score']}")
    print(f"Treatment: {info['treatment']}")
```

### Safety Assessment

```python
results = agent.search("aspirin and warfarin interaction", max_results=5)
safety = agent.assess_medical_safety("aspirin and warfarin interaction", results)

print(f"Risk Level: {safety['risk_level']}")
print(f"Requires Medical Advice: {safety['requires_medical_advice']}")
print(f"Warnings: {safety['safety_warnings']}")
```

### Format for LLM Context

```python
results = agent.search("What is pneumonia?", max_results=5)
formatted = agent.format_search_results(results)

# Pass formatted string to LLM as context
```

## Result Structure

```python
{
    'title': str,              # Page title
    'url': str,                # Page URL
    'source': str,             # Source name (Mayo Clinic, WebMD, etc.)
    'snippet': str,            # Search result snippet
    'content': str,            # Full crawled content (if crawling enabled)
    'crawled': bool,           # Whether content was crawled
    'word_count': int,         # Content word count
    'fetched_at': str,         # ISO timestamp
    
    'scores': {
        'relevance': float,    # 0.0 to 1.0
        'authority': float,    # 0.0 to 1.0
        'freshness': float,    # 0.0 to 1.0
        'combined': float      # 0.0 to 1.0
    },
    
    'extracted': {
        'title': str,
        'summary': str,
        'symptoms': [str],     # List of symptoms
        'causes': [str],       # List of causes
        'treatment': [str],    # List of treatments
        'sections': {          # Full section text
            'symptoms': str,
            'causes': str,
            'treatment': str
        }
    },
    
    'metadata': {
        'title': str,
        'description': str,
        'author': str,
        'published_date': str,
        'modified_date': str
    }
}
```

## Configuration

### Source Authority Scores

Configured in `utils/quality_scorer.py`:

```python
source_authority = {
    'mayoclinic.org': 1.0,
    'nih.gov': 1.0,
    'cdc.gov': 1.0,
    'medlineplus.gov': 0.95,
    'webmd.com': 0.85,
    'drugs.com': 0.80,
    # ... more sources
}
```

### Scoring Weights

```python
weights = {
    'relevance': 0.5,   # Query-content matching
    'authority': 0.3,   # Source trustworthiness
    'freshness': 0.2    # Content recency
}
```

### Crawler Settings

```python
crawler = WebCrawler(
    timeout=10,                    # Request timeout (seconds)
    max_retries=3,                 # Retry attempts
    delay_between_requests=1.0     # Rate limiting (seconds)
)
```

## Dependencies

Required packages:

```bash
pip install requests beautifulsoup4
```

Already included in project:
- `utils.logging`
- `utils.text_processing`
- `config`

## Testing

Run the test suite:

```bash
python test_search_agent.py
```

Tests include:
1. Basic search (no crawling)
2. Search with crawling and extraction
3. Medical information extraction
4. Safety assessment
5. Formatted output

## Integration with Backend

The SearchAgent is already integrated in `backend/main.py`:

```python
from agents import SearchAgent

search_agent = SearchAgent(enable_crawling=True)
search_agent.initialize()

# Use in query pipeline
results = search_agent.search(query, max_results=5)
```

## Frontend Integration

Frontend should display:

```javascript
// For each search result
{
  title: result.title,
  source: result.source,
  url: result.url,
  relevance_score: result.scores.relevance,
  authority_score: result.scores.authority,
  
  // Extracted content
  summary: result.extracted.summary,
  symptoms: result.extracted.symptoms,
  causes: result.extracted.causes,
  treatment: result.extracted.treatment
}
```

## Performance

- **Search**: ~1-2 seconds (DuckDuckGo API)
- **Crawl per URL**: ~2-3 seconds (with rate limiting)
- **Extract**: ~0.1 seconds per page
- **Score**: ~0.01 seconds per result

**Total for 5 results with crawling**: ~10-15 seconds

## Error Handling

- Failed crawls fall back to search snippets
- Failed extractions use generic extractor
- Missing scores default to moderate values
- All errors logged, pipeline continues

## Future Improvements

1. **Caching**: Cache crawled content to reduce latency
2. **Parallel Crawling**: Use asyncio for concurrent requests
3. **More Extractors**: Add extractors for more medical sites
4. **ML Scoring**: Train ML model for better relevance scoring
5. **Content Validation**: Verify medical accuracy with fact-checking

## Notes

- Always respect robots.txt and rate limits
- Medical content requires professional verification
- Include disclaimer: "Always consult healthcare professionals"
- Monitor crawling errors and adjust retry logic
