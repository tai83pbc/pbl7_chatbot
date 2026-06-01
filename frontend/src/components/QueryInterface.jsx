import React, { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import './QueryInterface.css';

function QueryInterface({ apiUrl }) {
  const [query, setQuery] = useState('');
  const [topK, setTopK] = useState(5);
  const [useWebSearch, setUseWebSearch] = useState(false);
  const [evaluate, setEvaluate] = useState(true);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await fetch(`${apiUrl}/query`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          query: query,
          top_k: topK,
          use_web_search: useWebSearch,
          evaluate: evaluate
        }),
      });

      const data = await response.json();

      if (data.success) {
        setResult(data);
      } else {
        setError(data.error || 'Query processing failed');
      }
    } catch (err) {
      setError('Failed to connect to server. Please check if the backend is running.');
      console.error('Query error:', err);
    } finally {
      setLoading(false);
    }
  };

  const exampleQueries = [
    "What are the symptoms of diabetes?",
    "How is Lyme disease transmitted?",
    "What causes liver inflammation?",
    "What are the treatment options for asthma?",
    "How is pneumonia diagnosed?"
  ];

  return (
    <div className="query-interface">
      <div className="query-form">
        <h2>Ask a Medical Question</h2>

        <form onSubmit={handleSubmit}>
          <div className="form-group">
            <label htmlFor="query">Your Question:</label>
            <textarea
              id="query"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Enter your medical question here..."
              rows={4}
              required
            />
          </div>

          <div className="form-options">
            <div className="form-group">
              <label htmlFor="topK">Number of Results:</label>
              <select
                id="topK"
                value={topK}
                onChange={(e) => setTopK(parseInt(e.target.value))}
              >
                <option value={3}>3</option>
                <option value={5}>5</option>
                <option value={10}>10</option>
                <option value={15}>15</option>
              </select>
            </div>

            <div className="form-group checkbox">
              <label>
                <input
                  type="checkbox"
                  checked={useWebSearch}
                  onChange={(e) => setUseWebSearch(e.target.checked)}
                />
                Use Web Search Fallback
              </label>
            </div>

            <div className="form-group checkbox">
              <label>
                <input
                  type="checkbox"
                  checked={evaluate}
                  onChange={(e) => setEvaluate(e.target.checked)}
                />
                Evaluate Response Quality
              </label>
            </div>
          </div>

          <button type="submit" disabled={loading || !query.trim()}>
            {loading ? 'Processing...' : 'Get Answer'}
          </button>
        </form>

        <div className="example-queries">
          <h3>Example Questions:</h3>
          <div className="example-buttons">
            {exampleQueries.map((example, index) => (
              <button
                key={index}
                type="button"
                onClick={() => setQuery(example)}
                className="example-button"
              >
                {example}
              </button>
            ))}
          </div>
        </div>
      </div>

      {error && (
        <div className="error-message">
          <h3>❌ Error</h3>
          <p>{error}</p>
        </div>
      )}

      {result && (
        <div className="query-result">
          <div className="result-section">
            <h3>📝 Answer</h3>
            <div className="answer-content">
              <ReactMarkdown>{result.answer}</ReactMarkdown>
            </div>
          </div>

          {result.refined_answer && (
            <div className="result-section">
              <h3>✨ Refined Answer</h3>
              <div className="answer-content refined">
                <ReactMarkdown>{result.refined_answer}</ReactMarkdown>
              </div>
            </div>
          )}

          {result.sources && result.sources.length > 0 && (
            <div className="result-section">
              <h3>📚 Sources ({result.sources.length})</h3>
              <ul className="sources-list">
                {result.sources.map((source, index) => (
                  <li key={index} className="source-item">
                    <div className="source-header">
                      <div className="source-title">
                        <strong>📄 {source.source || 'Unknown Source'}</strong>
                        <span className="source-type">{source.doc_type || 'unknown'}</span>
                        {source.doc_id && (
                          <span className="source-id">ID: {source.doc_id}</span>
                        )}
                      </div>
                      {source.url && (
                        <a
                          href={source.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="source-link"
                          title="Open source link"
                        >
                          🔗 Open Source
                        </a>
                      )}
                    </div>
                    {source.content_preview && (
                      <div className="source-preview">
                        {source.content_preview}
                      </div>
                    )}
                    {/* Show per-source score: embedding score for web search sources, relevance for others */}
                    {source.embedding_score !== undefined && source.embedding_score > 0 ? (
                      <div className="source-score">
                        Embedding Score: {(source.embedding_score * 100).toFixed(1)}%
                      </div>
                    ) : source.score !== undefined && (
                      <div className="source-score">
                        Relevance: {typeof source.score === 'number' ? (source.score * 100).toFixed(1) + '%' : source.score}
                        {source.scores && (
                          <span className="score-breakdown" title={`Authority: ${(source.scores.authority * 100).toFixed(0)}%, Freshness: ${(source.scores.freshness * 100).toFixed(0)}%`}>
                            {' '}(R:{(source.scores.relevance * 100).toFixed(0)}% A:{(source.scores.authority * 100).toFixed(0)}% F:{(source.scores.freshness * 100).toFixed(0)}%)
                          </span>
                        )}
                      </div>
                    )}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {result.timing && (
            <div className="result-section">
              <h3>⏱️ Performance</h3>
              <div className="timing-info">
                <p><strong>Total Time:</strong> {result.timing.total_time?.toFixed(2)}s</p>
                <p><strong>Retrieval:</strong> {result.timing.retrieval_time?.toFixed(2)}s</p>
                <p><strong>Generation:</strong> {result.timing.generation_time?.toFixed(2)}s</p>
                <p><strong>Refinement:</strong> {result.timing.refinement_time?.toFixed(2)}s</p>
                {result.timing.evaluation_time > 0 && (
                  <p><strong>Evaluation:</strong> {result.timing.evaluation_time?.toFixed(2)}s</p>
                )}
              </div>
            </div>
          )}

          {result.learned_info && (
            <div className="result-section">
              <h3>🧠 Learned Knowledge</h3>
              <div className="learned-info">
                {result.learned_info.from_learned_knowledge ? (
                  <div className="learned-from-kb">
                    <span className="learned-badge success">✓ From Knowledge Base</span>
                    <p><strong>Similarity:</strong> {(result.learned_info.similarity_score * 100).toFixed(1)}%</p>
                    <p><strong>Quality Score:</strong> {result.learned_info.quality_score?.toFixed(3)}</p>
                  </div>
                ) : (
                  <>
                    <p><strong>Used Web Search:</strong> {result.learned_info.used_web_search ? 'Yes' : 'No'}</p>
                    <p><strong>Saved to Knowledge Base:</strong> {result.learned_info.saved_to_knowledge_base ? '✓ Yes' : '✗ No'}</p>
                    {result.learned_info.quality_score > 0 && (
                      <p><strong>Quality Score:</strong> {result.learned_info.quality_score?.toFixed(3)}</p>
                    )}
                    {result.learned_info.evaluation_reason && (
                      <p><strong>Reason:</strong> {result.learned_info.evaluation_reason}</p>
                    )}
                  </>
                )}
              </div>
            </div>
          )}

          {result.safety_assessment && (
            <div className="result-section">
              <h3>⚠️ Safety Assessment</h3>
              <div className={`safety-assessment ${result.safety_assessment.risk_level}`}>
                <p><strong>Risk Level:</strong> {result.safety_assessment.risk_level.toUpperCase()}</p>
                <p><strong>Drug Query:</strong> {result.safety_assessment.is_drug_query ? 'Yes' : 'No'}</p>
                <p><strong>Requires Medical Advice:</strong> {result.safety_assessment.requires_medical_advice ? 'Yes' : 'No'}</p>
                {result.safety_assessment.safety_warnings && result.safety_assessment.safety_warnings.length > 0 && (
                  <div>
                    <strong>Safety Warnings:</strong>
                    <ul>
                      {result.safety_assessment.safety_warnings.map((warning, index) => (
                        <li key={index}>
                          {warning.level.toUpperCase()}: {warning.keyword} (source: {warning.source})
                        </li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </div>
          )}

          {result.search_decision && (
            <div className="result-section">
              <h3>🔍 Search Decision</h3>
              <div className="search-decision">
                <p><strong>Web Search Triggered:</strong> {result.search_decision.triggered_web_search ? 'Yes' : 'No'}</p>
                <p><strong>Query Clarity:</strong> {(result.search_decision.query_clarity * 100).toFixed(1)}%</p>
                <p><strong>Retrieval Confidence:</strong> {(result.search_decision.retrieval_confidence * 100).toFixed(1)}%</p>
                <p><strong>Embedding Similarity:</strong> {(result.search_decision.embedding_similarity * 100).toFixed(1)}%</p>
                {result.search_decision.web_search_save && result.search_decision.web_search_save.top_score > 0 && (
                  <p><strong>Web Search Score:</strong> {(result.search_decision.web_search_save.top_score * 100).toFixed(1)}% (saved: {result.search_decision.web_search_save.should_save ? 'Yes' : 'No'})</p>
                )}
                {result.search_decision.reasons && result.search_decision.reasons.length > 0 && (
                  <div>
                    <strong>Reasons:</strong>
                    <ul>
                      {result.search_decision.reasons.map((reason, index) => (
                        <li key={index}>{reason}</li>
                      ))}
                    </ul>
                  </div>
                )}
              </div>
            </div>
          )}

          {result.evaluation && (
            <div className="result-section">
              <h3>🎯 Quality Evaluation</h3>
              <div className="evaluation-info">
                {result.evaluation.pipeline_summary ? (
                  <>
                    <p><strong>Faithfulness (FCD):</strong> {result.evaluation.pipeline_summary.final_ths_score?.toFixed(3) || 'N/A'}</p>
                    <p><strong>Relevance (FGR):</strong> {result.evaluation.generation_evaluation?.kpi_metrics?.fgr?.toFixed(3) || 'N/A'}</p>
                    <p><strong>Clarity:</strong> {result.evaluation.pipeline_summary?.final_quality_score?.toFixed(3) || 'N/A'}</p>
                    <p><strong>Overall Quality:</strong> {result.evaluation.pipeline_summary?.total_improvement?.toFixed(3) || 'N/A'}</p>
                    <p><strong>Interpretation:</strong> {result.evaluation.pipeline_summary?.final_interpretation || 'N/A'}</p>
                  </>
                ) : result.evaluation.generation_evaluation ? (
                  <>
                    <p><strong>Faithfulness (FCD):</strong> {result.evaluation.generation_evaluation.kpi_metrics?.fcd?.toFixed(3) || 'N/A'}</p>
                    <p><strong>Relevance (FGR):</strong> {result.evaluation.generation_evaluation.kpi_metrics?.fgr?.toFixed(3) || 'N/A'}</p>
                    <p><strong>Clarity:</strong> {result.evaluation.generation_evaluation.kpi_metrics?.clarity_score?.toFixed(3) || 'N/A'}</p>
                    <p><strong>Overall Quality:</strong> {result.evaluation.generation_evaluation.kpi_metrics?.clarity_score?.toFixed(3) || 'N/A'}</p>
                    <p><strong>Interpretation:</strong> {result.evaluation.generation_evaluation.interpretation || 'N/A'}</p>
                  </>
                ) : (
                  <p>Evaluation data not available</p>
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default QueryInterface;