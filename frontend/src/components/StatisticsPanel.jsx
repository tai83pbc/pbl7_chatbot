import React, { useState, useEffect } from 'react';
import './StatisticsPanel.css';

function StatisticsPanel({ apiUrl }) {
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetchStatistics();
  }, []);

  const fetchStatistics = async () => {
    setLoading(true);
    setError(null);

    try {
      const response = await fetch(`${apiUrl}/statistics`);
      const data = await response.json();
      setStats(data);
    } catch (err) {
      setError('Failed to fetch statistics');
      console.error('Statistics error:', err);
    } finally {
      setLoading(false);
    }
  };

  if (loading) {
    return <div className="loading">Loading statistics...</div>;
  }

  if (error) {
    return <div className="error-message">{error}</div>;
  }

  if (!stats) {
    return <div className="error-message">No statistics available</div>;
  }

  return (
    <div className="statistics-panel">
      <h2>📊 System Statistics</h2>

      <div className="stats-grid">
        {/* Knowledge Base Stats */}
        <div className="stat-card">
          <h3>📚 Knowledge Base</h3>
          <div className="stat-item">
            <span className="stat-label">Total Documents:</span>
            <span className="stat-value">{stats.knowledge_base.total_documents.toLocaleString()}</span>
          </div>
          <div className="stat-item">
            <span className="stat-label">Total Embeddings:</span>
            <span className="stat-value">{stats.knowledge_base.total_embeddings.toLocaleString()}</span>
          </div>
          <div className="stat-item">
            <span className="stat-label">Documents by Type:</span>
            <div className="stat-breakdown">
              {Object.entries(stats.knowledge_base.documents_by_type || {}).map(([type, count]) => (
                <div key={type} className="breakdown-item">
                  <span className="breakdown-label">{type}:</span>
                  <span className="breakdown-value">{count.toLocaleString()}</span>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Query Stats */}
        <div className="stat-card">
          <h3>🔍 Query Performance</h3>
          <div className="stat-item">
            <span className="stat-label">Total Queries:</span>
            <span className="stat-value">{stats.queries.total_queries.toLocaleString()}</span>
          </div>
          <div className="stat-item">
            <span className="stat-label">Successful Queries:</span>
            <span className="stat-value">{stats.queries.successful_queries.toLocaleString()}</span>
          </div>
          <div className="stat-item">
            <span className="stat-label">Success Rate:</span>
            <span className="stat-value">{(stats.queries.success_rate * 100).toFixed(1)}%</span>
          </div>
          <div className="stat-item">
            <span className="stat-label">Avg Response Time:</span>
            <span className="stat-value">{stats.queries.average_response_time.toFixed(2)}s</span>
          </div>
        </div>

        {/* Learning Stats */}
        <div className="stat-card">
          <h3>🧠 Learning Activity</h3>
          <div className="stat-item">
            <span className="stat-label">Recent Learning (7 days):</span>
            <span className="stat-value">{stats.learning.recent_learning_activities}</span>
          </div>
          <div className="stat-item">
            <span className="stat-label">Learning by Type:</span>
            <div className="stat-breakdown">
              {Object.entries(stats.learning.learning_by_type || {}).map(([type, count]) => (
                <div key={type} className="breakdown-item">
                  <span className="breakdown-label">{type}:</span>
                  <span className="breakdown-value">{count}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      <button onClick={fetchStatistics} className="refresh-button">
        🔄 Refresh Statistics
      </button>
    </div>
  );
}

export default StatisticsPanel;