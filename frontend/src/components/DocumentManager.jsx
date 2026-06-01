import React, { useState, useEffect } from 'react';
import './DocumentManager.css';

function DocumentManager({ apiUrl }) {
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [showAddForm, setShowAddForm] = useState(false);
  const [newDoc, setNewDoc] = useState({
    content: '',
    source: '',
    doc_type: 'manual',
    metadata: ''
  });
  const [filterType, setFilterType] = useState('');

  useEffect(() => {
    fetchDocuments();
  }, [filterType]);

  const fetchDocuments = async () => {
    setLoading(true);
    setError(null);

    try {
      let url = `${apiUrl}/documents?limit=20`;
      if (filterType) {
        url += `&doc_type=${filterType}`;
      }

      const response = await fetch(url);
      const data = await response.json();
      setDocuments(data.documents || []);
    } catch (err) {
      setError('Failed to fetch documents');
      console.error('Documents error:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleAddDocument = async (e) => {
    e.preventDefault();

    try {
      const response = await fetch(`${apiUrl}/documents`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          content: newDoc.content,
          source: newDoc.source,
          doc_type: newDoc.doc_type,
          metadata: newDoc.metadata ? JSON.parse(newDoc.metadata) : {}
        }),
      });

      const data = await response.json();

      if (data.success) {
        alert('Document added successfully!');
        setNewDoc({ content: '', source: '', doc_type: 'manual', metadata: '' });
        setShowAddForm(false);
        fetchDocuments();
      } else {
        alert('Failed to add document: ' + data.message);
      }
    } catch (err) {
      alert('Failed to add document: ' + err.message);
    }
  };

  const handleDeleteDocument = async (docId) => {
    if (!confirm('Are you sure you want to delete this document?')) {
      return;
    }

    try {
      const response = await fetch(`${apiUrl}/documents/${docId}`, {
        method: 'DELETE',
      });

      const data = await response.json();

      if (data.success) {
        alert('Document deleted successfully!');
        fetchDocuments();
      } else {
        alert('Failed to delete document');
      }
    } catch (err) {
      alert('Failed to delete document: ' + err.message);
    }
  };

  const getDocTypeBadge = (type) => {
    const badges = {
      'textbook': '📚',
      'qa': '❓',
      'medical_text': '🏥',
      'web_search': '🌐',
      'manual': '✏️'
    };
    return badges[type] || '📄';
  };

  if (loading) {
    return <div className="loading">Loading documents...</div>;
  }

  if (error) {
    return <div className="error-message">{error}</div>;
  }

  return (
    <div className="document-manager">
      <h2>📚 Document Management</h2>

      <div className="document-controls">
        <div className="filter-section">
          <label htmlFor="filterType">Filter by Type:</label>
          <select
            id="filterType"
            value={filterType}
            onChange={(e) => setFilterType(e.target.value)}
          >
            <option value="">All Types</option>
            <option value="textbook">📚 Textbook</option>
            <option value="qa">❓ Q&A</option>
            <option value="medical_text">🏥 Medical Text</option>
            <option value="web_search">🌐 Web Search</option>
            <option value="manual">✏️ Manual</option>
          </select>
        </div>

        <button
          onClick={() => setShowAddForm(!showAddForm)}
          className="add-button"
        >
          {showAddForm ? 'Cancel' : '+ Add Document'}
        </button>
      </div>

      {showAddForm && (
        <div className="add-document-form">
          <h3>Add New Document</h3>
          <form onSubmit={handleAddDocument}>
            <div className="form-group">
              <label htmlFor="content">Content:</label>
              <textarea
                id="content"
                value={newDoc.content}
                onChange={(e) => setNewDoc({...newDoc, content: e.target.value})}
                rows={6}
                required
              />
            </div>

            <div className="form-row">
              <div className="form-group">
                <label htmlFor="source">Source:</label>
                <input
                  id="source"
                  type="text"
                  value={newDoc.source}
                  onChange={(e) => setNewDoc({...newDoc, source: e.target.value})}
                  required
                />
              </div>

              <div className="form-group">
                <label htmlFor="docType">Type:</label>
                <select
                  id="docType"
                  value={newDoc.doc_type}
                  onChange={(e) => setNewDoc({...newDoc, doc_type: e.target.value})}
                >
                  <option value="manual">✏️ Manual</option>
                  <option value="textbook">📚 Textbook</option>
                  <option value="qa">❓ Q&A</option>
                  <option value="medical_text">🏥 Medical Text</option>
                  <option value="web_search">🌐 Web Search</option>
                </select>
              </div>
            </div>

            <div className="form-group">
              <label htmlFor="metadata">Metadata (JSON):</label>
              <textarea
                id="metadata"
                value={newDoc.metadata}
                onChange={(e) => setNewDoc({...newDoc, metadata: e.target.value})}
                rows={3}
                placeholder='{"key": "value"}'
              />
            </div>

            <button type="submit">Add Document</button>
          </form>
        </div>
      )}

      <div className="documents-list">
        {documents.length === 0 ? (
          <p className="no-documents">No documents found.</p>
        ) : (
          documents.map((doc) => (
            <div key={doc.id} className="document-card">
              <div className="document-header">
                <span className="document-type">
                  {getDocTypeBadge(doc.doc_type)} {doc.doc_type}
                </span>
                <span className="document-source">{doc.source}</span>
                <span className="document-confidence">
                  {doc.doc_type === 'web_search' ? (
                    <span style={{color: '#888'}}>Web Search</span>
                  ) : (
                    <>Confidence: {(doc.confidence_score || 0).toFixed(2)}</>
                  )}
                </span>
                <button
                  onClick={() => handleDeleteDocument(doc.id)}
                  className="delete-button"
                >
                  🗑️
                </button>
              </div>

              <div className="document-content">
                {doc.content}
              </div>

              <div className="document-footer">
                <span className="document-learning">
                  Learning: {doc.learning_source}
                </span>
                <span className="document-date">
                  {new Date(doc.created_at).toLocaleString()}
                </span>
              </div>
            </div>
          ))
        )}
      </div>

      <button onClick={fetchDocuments} className="refresh-button">
        🔄 Refresh Documents
      </button>
    </div>
  );
}

export default DocumentManager;