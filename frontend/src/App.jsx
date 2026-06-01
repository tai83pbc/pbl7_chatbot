import React, { useState, useEffect } from 'react';
import QueryInterface from './components/QueryInterface';
import ChatInterface from './components/ChatInterface';
import StatisticsPanel from './components/StatisticsPanel';
import LearningPanel from './components/LearningPanel';
import DocumentManager from './components/DocumentManager';
import './App.css';

function App() {
  const [activeTab, setActiveTab] = useState('chat');
  const [systemStatus, setSystemStatus] = useState('loading');
  const [apiUrl, setApiUrl] = useState('http://localhost:8000');
  const [user, setUser] = useState(null);
  const [showLogin, setShowLogin] = useState(false);
  const [showRegister, setShowRegister] = useState(false);
  const [loginForm, setLoginForm] = useState({ username: '', password: '' });
  const [registerForm, setRegisterForm] = useState({ username: '', password: '', confirmPassword: '' });
  const [loginError, setLoginError] = useState('');
  const [registerError, setRegisterError] = useState('');

  useEffect(() => {
    checkSystemHealth();
    checkAuthStatus();
  }, []);

  const checkSystemHealth = async () => {
    try {
      const response = await fetch(`${apiUrl}/health`);
      const data = await response.json();
      setSystemStatus(data.status);
    } catch (error) {
      console.error('Health check failed:', error);
      setSystemStatus('error');
    }
  };

  const checkAuthStatus = async () => {
    const token = localStorage.getItem('auth_token');
    if (!token) {
      setShowLogin(true);
      return;
    }

    try {
      const response = await fetch(`${apiUrl}/auth/status`, {
        headers: { 'Authorization': `Bearer ${token}` }
      });
      const data = await response.json();
      if (data.authenticated) {
        setUser({ username: data.username, role: data.role });
        setShowLogin(false);
      } else {
        localStorage.removeItem('auth_token');
        setShowLogin(true);
      }
    } catch (error) {
      console.error('Auth check failed:', error);
      localStorage.removeItem('auth_token');
      setShowLogin(true);
    }
  };

  const handleLogin = async (e) => {
    e.preventDefault();
    setLoginError('');

    try {
      const response = await fetch(`${apiUrl}/auth/login`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(loginForm)
      });
      const data = await response.json();

      if (data.success) {
        localStorage.setItem('auth_token', data.token);
        setUser({ username: data.username, role: data.role });
        setShowLogin(false);
        setLoginForm({ username: '', password: '' });
      } else {
        setLoginError(data.message || 'Login failed');
      }
    } catch (error) {
      setLoginError('Connection error');
    }
  };

  const handleLogout = async () => {
    const token = localStorage.getItem('auth_token');
    if (token) {
      try {
        await fetch(`${apiUrl}/auth/logout`, {
          method: 'POST',
          headers: { 'Authorization': `Bearer ${token}` }
        });
      } catch (error) {
        console.error('Logout error:', error);
      }
    }
    localStorage.removeItem('auth_token');
    setUser(null);
    setShowLogin(true);
  };

  const handleRegister = async (e) => {
    e.preventDefault();
    setRegisterError('');

    if (registerForm.password !== registerForm.confirmPassword) {
      setRegisterError('Passwords do not match');
      return;
    }

    if (registerForm.password.length < 6) {
      setRegisterError('Password must be at least 6 characters');
      return;
    }

    try {
      const response = await fetch(`${apiUrl}/auth/register`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ username: registerForm.username, password: registerForm.password })
      });
      const data = await response.json();

      if (data.success) {
        setShowRegister(false);
        setRegisterForm({ username: '', password: '', confirmPassword: '' });
        alert('Registration successful! Please login.');
      } else {
        setRegisterError(data.message || 'Registration failed');
      }
    } catch (error) {
      setRegisterError('Connection error');
    }
  };

  // Show login modal if not authenticated
  if (showLogin) {
    return (
      <div className="login-page">
        <div className="login-box">
          <h2>🔐 Medical RAG System</h2>
          <p>Please login to continue</p>

          <form onSubmit={handleLogin} className="login-form">
            <div className="form-group">
              <label>Username</label>
              <input
                type="text"
                value={loginForm.username}
                onChange={(e) => setLoginForm({ ...loginForm, username: e.target.value })}
                placeholder="Enter username"
                required
              />
            </div>
            <div className="form-group">
              <label>Password</label>
              <input
                type="password"
                value={loginForm.password}
                onChange={(e) => setLoginForm({ ...loginForm, password: e.target.value })}
                placeholder="Enter password"
                required
              />
            </div>
            {loginError && <div className="error-message">{loginError}</div>}
            <button type="submit" className="login-button">Login</button>
          </form>

          <div className="register-link">
            <p>Don't have an account? <button onClick={() => { setShowRegister(true); setShowLogin(false); }}>Register here</button></p>
          </div>
        </div>
      </div>
    );
  }

  // Show register modal
  if (showRegister) {
    return (
      <div className="login-page">
        <div className="login-box">
          <h2>📝 Register</h2>
          <p>Create a new account</p>

          <form onSubmit={handleRegister} className="login-form">
            <div className="form-group">
              <label>Username</label>
              <input
                type="text"
                value={registerForm.username}
                onChange={(e) => setRegisterForm({ ...registerForm, username: e.target.value })}
                placeholder="Choose username (min 3 chars)"
                required
              />
            </div>
            <div className="form-group">
              <label>Password</label>
              <input
                type="password"
                value={registerForm.password}
                onChange={(e) => setRegisterForm({ ...registerForm, password: e.target.value })}
                placeholder="Choose password (min 6 chars)"
                required
              />
            </div>
            <div className="form-group">
              <label>Confirm Password</label>
              <input
                type="password"
                value={registerForm.confirmPassword}
                onChange={(e) => setRegisterForm({ ...registerForm, confirmPassword: e.target.value })}
                placeholder="Confirm password"
                required
              />
            </div>
            {registerError && <div className="error-message">{registerError}</div>}
            <button type="submit" className="login-button">Register</button>
          </form>

          <div className="register-link">
            <p>Already have an account? <button onClick={() => { setShowRegister(false); setShowLogin(true); }}>Login here</button></p>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="app">
      <header className="app-header">
        <div className="header-left">
          <h1>🏥 Medical RAG System</h1>
          <p className="subtitle">Continuous Learning Medical Question Answering</p>
        </div>
        <div className="header-right">
          <div className={`status-indicator ${systemStatus}`}>
            {systemStatus === 'healthy' ? '✅ Online' : '❌ Offline'}
          </div>
          <div className="user-info">
            <span>👤 {user?.username}</span>
            <button onClick={handleLogout} className="logout-button">Logout</button>
          </div>
        </div>
      </header>

      <nav className="app-nav">
        <button
          className={activeTab === 'chat' ? 'active' : ''}
          onClick={() => setActiveTab('chat')}
        >
          💬 Chat
        </button>
        <button
          className={activeTab === 'statistics' ? 'active' : ''}
          onClick={() => setActiveTab('statistics')}
        >
          📊 Statistics
        </button>
        <button
          className={activeTab === 'learning' ? 'active' : ''}
          onClick={() => setActiveTab('learning')}
        >
          🧠 Learning
        </button>
        <button
          className={activeTab === 'documents' ? 'active' : ''}
          onClick={() => setActiveTab('documents')}
        >
          📚 Documents
        </button>
      </nav>

      <main className="app-main">
        {activeTab === 'chat' && <ChatInterface apiUrl={apiUrl} user={user} />}
        {activeTab === 'statistics' && <StatisticsPanel apiUrl={apiUrl} />}
        {activeTab === 'learning' && <LearningPanel apiUrl={apiUrl} />}
        {activeTab === 'documents' && <DocumentManager apiUrl={apiUrl} />}
      </main>

      <footer className="app-footer">
        <p>Medical RAG System v1.0.0 | Built with Continuous Learning</p>
      </footer>
    </div>
  );
}

export default App;