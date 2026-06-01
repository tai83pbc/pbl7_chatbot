#!/bin/bash

# Medical RAG System - Startup Script
# This script starts both backend and frontend services

echo "=========================================="
echo "MEDICAL RAG SYSTEM WITH CONTINUOUS LEARNING"
echo "=========================================="

# Check if Python is installed
if ! command -v python &> /dev/null; then
    echo "Error: Python is not installed"
    exit 1
fi

# Check if Node.js is installed
if ! command -v node &> /dev/null; then
    echo "Error: Node.js is not installed"
    exit 1
fi

# Create necessary directories
echo "Creating directories..."
mkdir -p data logs

# Install Python dependencies if needed
if [ ! -d "venv" ]; then
    echo "Creating Python virtual environment..."
    python -m venv venv
fi

echo "Activating virtual environment..."
source venv/bin/activate 2>/dev/null || venv\Scripts\activate 2>/dev/null

echo "Installing Python dependencies..."
pip install -r requirements_full_stack.txt --quiet

# Install Node.js dependencies if needed
if [ ! -d "frontend/node_modules" ]; then
    echo "Installing Node.js dependencies..."
    cd frontend
    npm install --silent
    cd ..
fi

# Initialize database if needed
echo "Checking database..."
python -c "from database.manager import get_database_manager; get_database_manager().initialize()" 2>/dev/null

# Import embeddings if database is empty
python -c "
from database.manager import get_database_manager
db = get_database_manager()
stats = db.get_statistics()
if stats['knowledge_base']['total_documents'] == 0:
    print('Database is empty. Please run: python scripts/import_embeddings.py')
    exit(1)
" 2>/dev/null

if [ $? -ne 0 ]; then
    echo "Warning: Database is empty or embeddings not imported"
    echo "Run: python scripts/import_embeddings.py"
fi

# Start services
echo ""
echo "Starting services..."
echo "=========================================="

# Start backend in background
echo "Starting Backend API (http://localhost:8000)..."
python run_system.py &
BACKEND_PID=$!

# Wait for backend to start
echo "Waiting for backend to start..."
sleep 5

# Check if backend is running
if ! kill -0 $BACKEND_PID 2>/dev/null; then
    echo "Error: Backend failed to start"
    exit 1
fi

echo "✓ Backend started successfully"

# Start frontend
echo "Starting Frontend (http://localhost:3000)..."
cd frontend
npm run dev &
FRONTEND_PID=$!
cd ..

echo "✓ Frontend started successfully"

echo ""
echo "=========================================="
echo "SYSTEM STARTED SUCCESSFULLY"
echo "=========================================="
echo "Backend API: http://localhost:8000"
echo "Frontend UI: http://localhost:3000"
echo "API Docs:   http://localhost:8000/docs"
echo ""
echo "Press Ctrl+C to stop all services"
echo "=========================================="

# Function to cleanup on exit
cleanup() {
    echo ""
    echo "Stopping services..."
    kill $BACKEND_PID 2>/dev/null
    kill $FRONTEND_PID 2>/dev/null
    echo "Services stopped"
    exit 0
}

# Trap Ctrl+C
trap cleanup SIGINT SIGTERM

# Wait for services
wait