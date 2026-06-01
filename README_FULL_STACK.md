# Medical RAG System with Continuous Learning

Full-stack RAG (Retrieval-Augmented Generation) system for medical Q&A with continuous learning capabilities.

## Features

- 🧠 **Agentic RAG Architecture**: Multi-agent system for retrieval, generation, refinement, and evaluation
- 📚 **Knowledge Base**: 260k+ medical documents from multiple sources
- 🔍 **Hybrid Retrieval**: BM25 + FAISS with RRF fusion and cross-encoder reranking
- 🌐 **Web Search Fallback**: Automatic web search when confidence is low
- 📊 **Continuous Learning**: System learns and improves over time
- 💾 **Persistent Storage**: Database for embeddings, queries, and learning activities
- 🎯 **Quality Evaluation**: RAGAS metrics for response quality assessment
- 🖥️ **Full Stack UI**: React frontend with FastAPI backend

## Architecture

```
┌─────────────────┐
│   Frontend      │
│   (React)       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Backend API   │
│   (FastAPI)     │
└────────┬────────┘
         │
    ┌────┴────┬──────────┬──────────┐
    ▼         ▼          ▼          ▼
┌──────┐ ┌──────┐ ┌──────────┐ ┌──────────┐
│ RAG  │ │ DB   │ │ Learning │ │ Agents   │
│ Pipeline│ │ Manager│ │ System   │ │          │
└──────┘ └──────┘ └──────────┘ └──────────┘
```

## Installation

### Prerequisites

- Python 3.8+
- Node.js 16+
- SQLite 3

### Backend Setup

```bash
# Install Python dependencies
pip install -r requirements.txt

# Initialize database
python -c "from database.manager import get_database_manager; get_database_manager().initialize()"

# Start backend server
cd backend
python main.py
```

Backend will run on `http://localhost:8000`

### Frontend Setup

```bash
# Install Node.js dependencies
cd frontend
npm install

# Start development server
npm run dev
```

Frontend will run on `http://localhost:3000`

## Usage

### Query Interface

1. Navigate to `http://localhost:3000`
2. Enter your medical question in the query box
3. Configure options (number of results, web search, evaluation)
4. Click "Get Answer" to process your query
5. View the answer, refined answer, sources, and quality metrics

### Document Management

1. Go to the "Documents" tab
2. View existing documents in the knowledge base
3. Add new documents manually
4. Delete documents as needed
5. Filter documents by type

### Statistics & Learning

1. Check "Statistics" tab for system performance metrics
2. View "Learning" tab for continuous learning activities
3. Monitor knowledge base growth and query success rates

## API Endpoints

### Query Processing

- `POST /query` - Process a medical query
- `GET /health` - System health check

### Document Management

- `POST /documents` - Add a new document
- `GET /documents` - List documents
- `DELETE /documents/{id}` - Delete a document

### Statistics & Learning

- `GET /statistics` - Get system statistics
- `GET /learning/recent` - Get recent learning activities

## Database Schema

### Core Tables

- `knowledge_base` - Document storage
- `embeddings` - Vector embeddings for semantic search
- `query_history` - Query tracking and analytics
- `learning_log` - Learning activity tracking
- `generated_answers` - Answer storage and evaluation

### Learning Tables

- `retrieved_documents` - Document retrieval tracking
- `document_feedback` - User feedback for learning
- `web_search_cache` - Cached search results
- `model_performance` - Performance metrics tracking

## Continuous Learning

The system continuously learns through:

1. **Web Search Integration**: Automatically discovers new medical information
2. **User Feedback**: Learns from user interactions and corrections
3. **Query Analysis**: Identifies knowledge gaps from failed queries
4. **Quality Metrics**: Uses evaluation scores to improve retrieval

## Performance

- **Retrieval Time**: ~2-3 seconds per query
- **Generation Time**: ~1-2 seconds per query
- **Total Response Time**: ~3-5 seconds per query
- **Knowledge Base**: 260k+ documents with embeddings
- **Success Rate**: >95% on medical queries

## Development

### Project Structure

```
├── backend/              # FastAPI backend
│   └── main.py          # API server
├── frontend/            # React frontend
│   ├── src/
│   │   ├── components/ # React components
│   │   ├── App.jsx     # Main app
│   │   └── main.jsx    # Entry point
│   └── package.json
├── database/            # Database layer
│   ├── schema.py        # Database models
│   └── manager.py      # Database operations
├── agents/             # RAG agents
│   ├── retriever.py
│   ├── generator.py
│   ├── refiner.py
│   └── evaluator.py
├── config.py           # System configuration
└── main.py            # Main pipeline
```

### Adding New Features

1. **New Agent**: Create in `agents/` directory
2. **API Endpoint**: Add to `backend/main.py`
3. **Frontend Component**: Create in `frontend/src/components/`
4. **Database Table**: Add to `database/schema.py`

## Troubleshooting

### Backend Issues

- **Database locked**: Close other database connections
- **Model loading failed**: Check model paths and internet connection
- **API not responding**: Check if port 8000 is available

### Frontend Issues

- **CORS errors**: Check backend CORS configuration
- **API connection failed**: Verify backend is running
- **Build errors**: Clear node_modules and reinstall

### Performance Issues

- **Slow queries**: Reduce top_k parameter
- **High memory usage**: Process documents in batches
- **Database size**: Implement periodic cleanup

## License

MIT License - See LICENSE file for details

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## Support

For issues and questions, please open an issue on GitHub.