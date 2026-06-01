"""
Run the complete Medical RAG System with Continuous Learning
This script starts the backend API with learning capabilities
"""

import sys
import argparse
from pathlib import Path
import uvicorn
import logging

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def check_dependencies():
    """Check if all dependencies are installed"""
    logger.info("Checking dependencies...")

    missing_deps = []

    try:
        import fastapi
        logger.info("✓ FastAPI")
    except ImportError:
        missing_deps.append("fastapi")

    try:
        import sqlalchemy
        logger.info("✓ SQLAlchemy")
    except ImportError:
        missing_deps.append("sqlalchemy")

    try:
        import torch
        logger.info("✓ PyTorch")
    except ImportError:
        missing_deps.append("torch")

    try:
        import sentence_transformers
        logger.info("✓ Sentence Transformers")
    except ImportError:
        missing_deps.append("sentence-transformers")

    if missing_deps:
        logger.error(f"Missing dependencies: {', '.join(missing_deps)}")
        logger.info("Install with: pip install -r requirements_full_stack.txt")
        return False

    logger.info("All dependencies installed ✓")
    return True


def initialize_database():
    """Initialize the database"""
    logger.info("Initializing database...")

    try:
        from database.manager import get_database_manager

        db = get_database_manager()
        stats = db.get_statistics()

        logger.info(f"✓ Database initialized")
        logger.info(f"  Documents: {stats['knowledge_base']['total_documents']}")
        logger.info(f"  Embeddings: {stats['knowledge_base']['total_embeddings']}")

        return True

    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
        return False


def initialize_learning_agent():
    """Initialize the continuous learning agent"""
    logger.info("Initializing learning agent...")

    try:
        from agents import get_learning_agent

        agent = get_learning_agent()
        stats = agent.get_learning_statistics()

        logger.info("✓ Learning agent initialized")
        logger.info(f"  Knowledge base size: {stats['knowledge_base_size']}")
        logger.info(f"  Recent learning activities: {stats['recent_learning_activities']}")

        return True

    except Exception as e:
        logger.error(f"Failed to initialize learning agent: {e}")
        return False


def import_embeddings_if_needed():
    """Import embeddings if database is empty"""
    logger.info("Checking if embeddings need to be imported...")

    try:
        from database.manager import get_database_manager

        db = get_database_manager()
        stats = db.get_statistics()

        if stats['knowledge_base']['total_documents'] == 0:
            logger.info("Database is empty. Importing embeddings...")

            import subprocess
            result = subprocess.run(
                [sys.executable, "scripts/import_embeddings.py"],
                cwd=str(project_root),
                capture_output=True,
                text=True
            )

            if result.returncode == 0:
                logger.info("✓ Embeddings imported successfully")
                logger.info(result.stdout)
            else:
                logger.error(f"Failed to import embeddings: {result.stderr}")
                return False
        else:
            logger.info("✓ Database already contains data")

        return True

    except Exception as e:
        logger.error(f"Error checking embeddings: {e}")
        return False


def start_backend(host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
    """Start the backend API server"""
    logger.info("Starting backend API server...")

    try:
        # Import the app
        from backend.main import app

        logger.info(f"Server will be available at: http://{host}:{port}")
        logger.info("API Documentation: http://{}:{}/docs".format(host, port))

        uvicorn.run(
            app,
            host=host,
            port=port,
            reload=reload,
            log_level="info"
        )

    except Exception as e:
        logger.error(f"Failed to start backend: {e}")
        return False


def main():
    """Main function to run the complete system"""
    parser = argparse.ArgumentParser(
        description="Run Medical RAG System with Continuous Learning"
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host to bind to (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind to (default: 8000)"
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development"
    )
    parser.add_argument(
        "--import-embeddings",
        action="store_true",
        help="Force import embeddings even if database has data"
    )
    parser.add_argument(
        "--skip-deps-check",
        action="store_true",
        help="Skip dependency check"
    )

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("MEDICAL RAG SYSTEM WITH CONTINUOUS LEARNING")
    logger.info("=" * 60)

    # Check dependencies
    if not args.skip_deps_check:
        if not check_dependencies():
            logger.error("Dependency check failed. Exiting.")
            sys.exit(1)

    # Initialize database
    if not initialize_database():
        logger.error("Database initialization failed. Exiting.")
        sys.exit(1)

    # Import embeddings if needed
    if args.import_embeddings:
        logger.info("Forcing embedding import...")
        import_embeddings_if_needed()
    else:
        # Skip auto import for now to test system startup
        logger.info("Skipping automatic embedding import. Run manually with: python scripts/import_embeddings.py")
        # import_embeddings_if_needed()

    # Initialize learning agent
    if not initialize_learning_agent():
        logger.warning("Learning agent initialization failed. Continuing without it.")

    # Start backend
    logger.info("=" * 60)
    logger.info("STARTING BACKEND API")
    logger.info("=" * 60)

    try:
        start_backend(
            host=args.host,
            port=args.port,
            reload=args.reload
        )
    except KeyboardInterrupt:
        logger.info("Shutting down...")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()