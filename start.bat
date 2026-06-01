@echo off
REM Medical RAG System - Startup Script for Windows
REM This script starts both backend and frontend services

echo ==========================================
echo MEDICAL RAG SYSTEM WITH CONTINUOUS LEARNING
echo ==========================================

REM Create necessary directories
echo Creating directories...
if not exist "data" mkdir data
if not exist "logs" mkdir logs

REM Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: Python is not installed
    exit /b 1
)

REM Check if Node.js is installed
node --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: Node.js is not installed
    exit /b 1
)

REM Create virtual environment if it doesn't exist
if not exist "venv" (
    echo Creating Python virtual environment...
    python -m venv venv
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Install Python dependencies
echo Installing Python dependencies...
pip install -r requirements_full_stack.txt --quiet

REM Install Node.js dependencies if needed
if not exist "frontend\node_modules" (
    echo Installing Node.js dependencies...
    cd frontend
    call npm install --silent
    cd ..
)

REM Initialize database
echo Checking database...
python -c "from database.manager import get_database_manager; get_database_manager().initialize()" 2>nul

REM Import embeddings if needed
echo Checking embeddings...
python -c "from database.manager import get_database_manager; db = get_database_manager(); stats = db.get_statistics(); exit(0 if stats['knowledge_base']['total_documents'] > 0 else 1)" 2>nul
if %errorlevel% neq 0 (
    echo Warning: Database is empty or embeddings not imported
    echo Run: python scripts/import_embeddings.py
)

REM Start services
echo.
echo Starting services...
echo ==========================================

REM Start backend in new window
echo Starting Backend API (http://localhost:8000)...
start "Medical RAG Backend" python run_system.py

REM Wait for backend to start
echo Waiting for backend to start...
timeout /t 5 /nobreak >nul

REM Start frontend in new window
echo Starting Frontend (http://localhost:3000)...
cd frontend
start "Medical RAG Frontend" npm run dev
cd ..

echo.
echo ==========================================
echo SYSTEM STARTED SUCCESSFULLY
echo ==========================================
echo Backend API: http://localhost:8000
echo Frontend UI: http://localhost:3000
echo API Docs:   http://localhost:8000/docs
echo.
echo Close this window to stop all services
echo ==========================================

REM Keep script running
pause