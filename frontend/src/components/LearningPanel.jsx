import React, { useState, useEffect } from 'react';
import './LearningPanel.css';

function LearningPanel({ apiUrl }) {
  const [activities, setActivities] = useState([]);
  const [stats, setStats] = useState(null);
  const [learnedKnowledge, setLearnedKnowledge] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetchLearningData();
  }, []);

  const fetchLearningData = async () => {
    setLoading(true);
    setError(null);

    try {
      const [activitiesRes, statsRes] = await Promise.all([
        fetch(`${apiUrl}/learning/recent?limit=10`),
        fetch(`${apiUrl}/learning/stats`)
      ]);

      const activitiesData = await activitiesRes.json();
      const statsData = await statsRes.json();

      setActivities(activitiesData.activities || []);
      setStats(statsData);

      // Fetch learned knowledge entries
      const knowledgeRes = await fetch(`${apiUrl}/learning/knowledge?limit=20`);
      const knowledgeData = await knowledgeRes.json();
      setLearnedKnowledge(knowledgeData.knowledge || []);
    } catch (err) {
      setError('Failed to fetch learning data');
      console.error('Learning error:', err);
    } finally {
      setLoading(false);
    }
  };

  const getLearningTypeIcon = (type) => {
    const icons = {
      'web_search': '🌐',
      'user_feedback': '👤',
      'auto_expansion': '🤖',
      'manual_update': '✏️',
      'initial': '📥'
    };
    return icons[type] || '📊';
  };

  const getStatusBadge = (status) => {
    const badges = {
      'success': '✅',
      'failed': '❌',
      'partial': '⚠️'
    };
    return badges[status] || '❓';
  };

  if (loading) {
    return <div className="loading">Loading learning activities...</div>;
  }

  if (error) {
    return <div className="error-message">{error}</div>;
  }

  return (
    <div className="learning-panel">
      <h2>🧠 Continuous Learning</h2>

      {stats && (
        <div className="learning-stats">
          <h3>📊 Learning Statistics</h3>
          <div className="stats-grid">
            <div className="stat-card">
              <div className="stat-value">{stats.total_entries || stats.total_learned || 0}</div>
              <div className="stat-label">Total Learned</div>
            </div>
            <div className="stat-card">
              <div className="stat-value">{stats.from_web_search || stats.learned_from_search || 0}</div>
              <div className="stat-label">From Web Search</div>
            </div>
            <div className="stat-card">
              <div className="stat-value">{(stats.average_quality || stats.average_quality_score || 0).toFixed(2)}</div>
              <div className="stat-label">Avg Quality Score</div>
            </div>
            <div className="stat-card">
              <div className="stat-value">{stats.total_queries || 0}</div>
              <div className="stat-label">Total Queries</div>
            </div>
          </div>
        </div>
      )}

      <div className="learned-knowledge">
        <h3>📚 Learned Knowledge Base</h3>
        <p className="learned-info">
          High-quality query-answer pairs automatically saved from web search results.
          Quality threshold: <strong>0.7</strong>
        </p>

        {learnedKnowledge.length === 0 ? (
          <p className="no-knowledge">No learned knowledge yet. Query something that triggers web search!</p>
        ) : (
          <div className="knowledge-list">
            {learnedKnowledge.map((item, index) => (
              <div key={index} className="knowledge-card">
                <div className="knowledge-header">
                  <span className="knowledge-query">{item.query}</span>
                  <span className={`quality-badge ${item.quality_score >= 0.8 ? 'high' : 'medium'}`}>
                    {item.quality_score?.toFixed(2)}
                  </span>
                </div>
                <div className="knowledge-answer">{item.answer?.substring(0, 200)}...</div>
                <div className="knowledge-meta">
                  <span>Learned: {new Date(item.timestamp).toLocaleString()}</span>
                  {item.learned_from_search && <span className="from-search">🌐 From Web Search</span>}
                  {item.similarity !== undefined && (
                    <span className="similarity">🔗 Similarity: {(item.similarity * 100).toFixed(1)}%</span>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="learning-activities">
        <h3>📈 Recent Learning Activities</h3>

        {activities.length === 0 ? (
          <p className="no-activities">No learning activities recorded yet.</p>
        ) : (
          <div className="activities-list">
            {activities.map((activity) => (
              <div key={activity.id} className="activity-card">
                <div className="activity-header">
                  <span className="activity-icon">
                    {getLearningTypeIcon(activity.learning_type)}
                  </span>
                  <span className="activity-type">
                    {activity.learning_type.replace('_', ' ').toUpperCase()}
                  </span>
                  <span className="activity-status">
                    {getStatusBadge(activity.status)}
                  </span>
                  <span className="activity-time">
                    {new Date(activity.created_at).toLocaleString()}
                  </span>
                </div>

                <div className="activity-details">
                  {activity.source_query && (
                    <div className="activity-query">
                      <strong>Source Query:</strong> {activity.source_query}
                    </div>
                  )}

                  <div className="activity-metrics">
                    {activity.documents_added > 0 && (
                      <span className="metric added">+{activity.documents_added} docs</span>
                    )}
                    {activity.documents_updated > 0 && (
                      <span className="metric updated">~{activity.documents_updated} docs</span>
                    )}
                    {activity.documents_removed > 0 && (
                      <span className="metric removed">-{activity.documents_removed} docs</span>
                    )}
                    {activity.confidence_improvement > 0 && (
                      <span className="metric improvement">
                        +{activity.confidence_improvement.toFixed(3)} confidence
                      </span>
                    )}
                    {activity.processing_time > 0 && (
                      <span className="metric time">
                        {activity.processing_time.toFixed(2)}s
                      </span>
                    )}
                  </div>

                  {activity.error_message && (
                    <div className="activity-error">
                      <strong>Error:</strong> {activity.error_message}
                    </div>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <button onClick={fetchLearningData} className="refresh-button">
        🔄 Refresh All
      </button>
    </div>
  );
}

export default LearningPanel;