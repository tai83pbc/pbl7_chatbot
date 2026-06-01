import React, { useState, useEffect, useRef } from 'react';
import ReactMarkdown from 'react-markdown';
import './ChatInterface.css';

function ChatInterface({ apiUrl, user }) {
  const [conversations, setConversations] = useState([]);
  const [currentConversation, setCurrentConversation] = useState(null);
  const [messages, setMessages] = useState([]);
  const [inputMessage, setInputMessage] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [showSidebar, setShowSidebar] = useState(true);
  const [editingTitle, setEditingTitle] = useState(false);
  const [newTitle, setNewTitle] = useState('');
  const messagesEndRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => {
    loadConversations();
  }, []);

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  const getAuthHeaders = () => {
    const token = localStorage.getItem('auth_token');
    return { 'Authorization': `Bearer ${token}`, 'Content-Type': 'application/json' };
  };

  // Load all conversations for user
  const loadConversations = async () => {
    try {
      const response = await fetch(`${apiUrl}/conversations`, {
        headers: getAuthHeaders()
      });
      const data = await response.json();
      if (data.success) {
        setConversations(data.conversations || []);
      }
    } catch (error) {
      console.error('Failed to load conversations:', error);
    }
  };

  // Load a specific conversation with messages
  const loadConversation = async (conversationId) => {
    try {
      const response = await fetch(`${apiUrl}/conversations/${conversationId}`, {
        headers: getAuthHeaders()
      });
      const data = await response.json();
      if (data.success) {
        setCurrentConversation(data.conversation);
        setMessages(data.messages || []);
        setNewTitle(data.conversation?.title || '');
      }
    } catch (error) {
      console.error('Failed to load conversation:', error);
    }
  };

  // Create new conversation
  const createNewConversation = async () => {
    try {
      const response = await fetch(`${apiUrl}/conversations`, {
        method: 'POST',
        headers: getAuthHeaders(),
        body: JSON.stringify({ title: 'New Conversation' })
      });
      const data = await response.json();
      if (data.success) {
        await loadConversations();
        setCurrentConversation({ id: data.conversation_id, title: data.title });
        setMessages([]);
      }
    } catch (error) {
      console.error('Failed to create conversation:', error);
    }
  };

  // Delete conversation
  const deleteConversation = async (e, conversationId) => {
    e.stopPropagation();
    if (!confirm('Delete this conversation?')) return;

    try {
      const response = await fetch(`${apiUrl}/conversations/${conversationId}`, {
        method: 'DELETE',
        headers: getAuthHeaders()
      });
      const data = await response.json();
      if (data.success) {
        if (currentConversation?.id === conversationId) {
          setCurrentConversation(null);
          setMessages([]);
        }
        await loadConversations();
      }
    } catch (error) {
      console.error('Failed to delete conversation:', error);
    }
  };

  // Update conversation title
  const updateTitle = async () => {
    if (!currentConversation || !newTitle.trim()) return;

    try {
      const response = await fetch(`${apiUrl}/conversations/${currentConversation.id}/title`, {
        method: 'PUT',
        headers: getAuthHeaders(),
        body: JSON.stringify({ title: newTitle })
      });
      const data = await response.json();
      if (data.success) {
        setCurrentConversation({ ...currentConversation, title: newTitle });
        await loadConversations();
      }
    } catch (error) {
      console.error('Failed to update title:', error);
    }
    setEditingTitle(false);
  };

  // Send message
  const sendMessage = async (e) => {
    e.preventDefault();
    if (!inputMessage.trim() || isLoading) return;

    const query = inputMessage.trim();
    setInputMessage('');
    setIsLoading(true);

    // Optimistically add user message
    const userMsg = { role: 'user', content: query, created_at: new Date().toISOString() };
    setMessages(prev => [...prev, userMsg]);

    try {
      const response = await fetch(`${apiUrl}/chat`, {
        method: 'POST',
        headers: getAuthHeaders(),
        body: JSON.stringify({
          query: query,
          conversation_id: currentConversation?.id,
          top_k: 5,
          evaluate: true,
          use_web_search: false
        })
      });

      const data = await response.json();

      if (data.success) {
        // Reload conversation to get all messages including the new ones
        await loadConversation(data.conversation_id);

        // Update conversation list (may have new conversation)
        if (!currentConversation || currentConversation.id !== data.conversation_id) {
          await loadConversations();
        }
        setCurrentConversation({ id: data.conversation_id, title: 'New Conversation' });
      } else {
        // Add error message
        const errorMsg = { role: 'assistant', content: `Error: ${data.error || 'Something went wrong'}`, created_at: new Date().toISOString() };
        setMessages(prev => [...prev, errorMsg]);
      }
    } catch (error) {
      console.error('Failed to send message:', error);
      const errorMsg = { role: 'assistant', content: 'Failed to connect to server. Please try again.', created_at: new Date().toISOString() };
      setMessages(prev => [...prev, errorMsg]);
    } finally {
      setIsLoading(false);
      inputRef.current?.focus();
    }
  };

  // Format time
  const formatTime = (isoString) => {
    const date = new Date(isoString);
    return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  };

  const formatDate = (isoString) => {
    const date = new Date(isoString);
    const today = new Date();
    const yesterday = new Date(today);
    yesterday.setDate(yesterday.getDate() - 1);

    if (date.toDateString() === today.toDateString()) return 'Today';
    if (date.toDateString() === yesterday.toDateString()) return 'Yesterday';
    return date.toLocaleDateString();
  };

  // Group messages by date
  const groupedMessages = () => {
    const groups = {};
    messages.forEach(msg => {
      const date = formatDate(msg.created_at);
      if (!groups[date]) groups[date] = [];
      groups[date].push(msg);
    });
    return groups;
  };

  return (
    <div className="chat-interface">
      {/* Sidebar */}
      <div className={`chat-sidebar ${showSidebar ? 'open' : ''}`}>
        <div className="sidebar-header">
          <h3>💬 Chat History</h3>
          <button className="new-chat-btn" onClick={createNewConversation}>
            + New Chat
          </button>
        </div>

        <div className="conversations-list">
          {conversations.length === 0 ? (
            <div className="no-conversations">
              <p>No conversations yet</p>
              <small>Start a new chat to see it here</small>
            </div>
          ) : (
            conversations.map(conv => (
              <div
                key={conv.id}
                className={`conversation-item ${currentConversation?.id === conv.id ? 'active' : ''}`}
                onClick={() => loadConversation(conv.id)}
              >
                <div className="conversation-content">
                  <span className="conversation-title">{conv.title || 'New Conversation'}</span>
                  <span className="conversation-date">{formatDate(conv.updated_at)}</span>
                </div>
                <button
                  className="delete-conv-btn"
                  onClick={(e) => deleteConversation(e, conv.id)}
                  title="Delete conversation"
                >
                  🗑️
                </button>
              </div>
            ))
          )}
        </div>

        <div className="sidebar-footer">
          <div className="user-info-sidebar">
            <span>👤 {user?.username}</span>
          </div>
        </div>
      </div>

      {/* Main chat area */}
      <div className="chat-main">
        {/* Chat header */}
        <div className="chat-header">
          <button className="toggle-sidebar-btn" onClick={() => setShowSidebar(!showSidebar)}>
            {showSidebar ? '◀' : '▶'}
          </button>

          {currentConversation && (
            <div className="chat-header-title">
              {editingTitle ? (
                <input
                  type="text"
                  value={newTitle}
                  onChange={(e) => setNewTitle(e.target.value)}
                  onBlur={updateTitle}
                  onKeyDown={(e) => e.key === 'Enter' && updateTitle()}
                  autoFocus
                  className="title-input"
                />
              ) : (
                <h2 onClick={() => setEditingTitle(true)} title="Click to edit">
                  {currentConversation.title || 'New Conversation'} ✏️
                </h2>
              )}
            </div>
          )}
        </div>

        {/* Messages area */}
        <div className="chat-messages">
          {!currentConversation ? (
            <div className="no-chat-selected">
              <div className="welcome-message">
                <h2>🏥 Medical RAG Chat</h2>
                <p>Welcome! Select a conversation from the sidebar or start a new one.</p>
                <button onClick={createNewConversation} className="start-chat-btn">
                  Start New Conversation
                </button>
              </div>
            </div>
          ) : messages.length === 0 ? (
            <div className="empty-chat">
              <h3>Start the conversation</h3>
              <p>Ask a medical question to begin</p>
              <div className="example-prompts">
                <button onClick={() => setInputMessage("What are the symptoms of diabetes?")}>
                  What are the symptoms of diabetes?
                </button>
                <button onClick={() => setInputMessage("How is Lyme disease transmitted?")}>
                  How is Lyme disease transmitted?
                </button>
                <button onClick={() => setInputMessage("What causes liver inflammation?")}>
                  What causes liver inflammation?
                </button>
              </div>
            </div>
          ) : (
            <>
              {Object.entries(groupedMessages()).map(([date, msgs]) => (
                <div key={date} className="message-group">
                  <div className="date-divider">
                    <span>{date}</span>
                  </div>
                  {msgs.map((msg, idx) => (
                    <div key={msg.id || idx} className={`message ${msg.role}`}>
                      <div className="message-avatar">
                        {msg.role === 'user' ? '👤' : '🤖'}
                      </div>
                      <div className="message-content">
                        <div className="message-header">
                          <span className="message-role">{msg.role === 'user' ? 'You' : 'Assistant'}</span>
                          <span className="message-time">{formatTime(msg.created_at)}</span>
                        </div>
                        <div className="message-text">
                          <ReactMarkdown>{msg.content}</ReactMarkdown>
                        </div>
                        {msg.role === 'assistant' && msg.sources_used && msg.sources_used.length > 0 && (
                          <div className="message-sources">
                            <details>
                              <summary>📚 View {msg.sources_used.length} Sources</summary>
                              <div className="sources-grid">
                                {msg.sources_used.map((source, i) => {
                                  const isWebSearch = source.doc_type === 'web_search' || source.url;
                                  return (
                                    <div key={i} className={`source-card ${isWebSearch ? 'web-search' : ''}`}>
                                      <div className="source-info">
                                        <span className="source-name">
                                          {source.source || 'Unknown Source'}
                                        </span>
                                        <div className="source-badges">
                                          {source.doc_type && (
                                            <span className={`source-type-badge ${source.doc_type}`}>
                                              {source.doc_type}
                                            </span>
                                          )}
                                          {source.doc_id && (
                                            <span className="source-id-badge">ID: {source.doc_id}</span>
                                          )}
                                          {isWebSearch && (
                                            <span className="web-search-badge">🌐 Web</span>
                                          )}
                                        </div>
                                      </div>
                                      <div className="source-meta">
                                        {source.score !== undefined && (
                                          <span className="source-score">
                                            Relevance: {(source.score * 100).toFixed(0)}%
                                            {source.scores && (
                                              <span title={`Authority: ${(source.scores.authority * 100).toFixed(0)}%, Freshness: ${(source.scores.freshness * 100).toFixed(0)}%`}>
                                                {' '}(R:{(source.scores.relevance * 100).toFixed(0)}% A:{(source.scores.authority * 100).toFixed(0)}% F:{(source.scores.freshness * 100).toFixed(0)}%)
                                              </span>
                                            )}
                                          </span>
                                        )}
                                        {source.url && (
                                          <a
                                            href={source.url}
                                            target="_blank"
                                            rel="noopener noreferrer"
                                            className="source-link"
                                            title="Click to open source website"
                                          >
                                            🔗 Open Source →
                                          </a>
                                        )}
                                      </div>
                                    </div>
                                  );
                                })}
                              </div>
                            </details>
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              ))}
            </>
          )}

          {isLoading && (
            <div className="message assistant loading">
              <div className="message-avatar">🤖</div>
              <div className="message-content">
                <div className="message-header">
                  <span className="message-role">Assistant</span>
                </div>
                <div className="message-text loading-text">
                  <span className="dot">.</span><span className="dot">.</span><span className="dot">.</span>
                </div>
              </div>
            </div>
          )}

          <div ref={messagesEndRef} />
        </div>

        {/* Input area */}
        <div className="chat-input-area">
          <form onSubmit={sendMessage} className="chat-input-form">
            <input
              ref={inputRef}
              type="text"
              value={inputMessage}
              onChange={(e) => setInputMessage(e.target.value)}
              placeholder="Ask a medical question..."
              disabled={isLoading}
              className="chat-input"
            />
            <button
              type="submit"
              disabled={!inputMessage.trim() || isLoading}
              className="send-btn"
            >
              {isLoading ? '...' : '➤'}
            </button>
          </form>
          <div className="input-hint">
            Medical questions are processed through RAG pipeline with source citation
          </div>
        </div>
      </div>
    </div>
  );
}

export default ChatInterface;