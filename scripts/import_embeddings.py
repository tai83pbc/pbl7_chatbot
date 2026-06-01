"""
Import existing embeddings into database for continuous learning
This script loads existing FAISS embeddings and stores them in the database
"""

import sys
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
import pickle

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from database.manager import get_database_manager
from config import DATA_DIR, VECTOR_DB_DIR, EMBEDDING_MODEL


def load_existing_embeddings():
    """Load existing embeddings from FAISS index and data files"""
    print("Loading existing embeddings...")

    embeddings_data = []

    # Try to load from different possible locations
    possible_paths = [
        VECTOR_DB_DIR / "faiss_index_en",
        DATA_DIR / "faiss_index_en",
        Path("Knowlegde Base/faiss_index_en"),
        Path("vector_db")
    ]

    embeddings_path = None
    for path in possible_paths:
        if path.exists():
            embeddings_path = path
            break

    if not embeddings_path:
        print("Warning: No existing embeddings found. Starting with empty database.")
        return []

    try:
        # Try to load pickle files with embeddings
        pickle_files = list(embeddings_path.glob("*.pkl")) + list(embeddings_path.glob("*.pickle"))

        if pickle_files:
            print(f"Found {len(pickle_files)} pickle files")

            for pickle_file in pickle_files:
                try:
                    with open(pickle_file, 'rb') as f:
                        data = pickle.load(f)

                    if isinstance(data, dict):
                        # Handle dictionary format
                        if 'embeddings' in data:
                            embeddings_data.extend(data['embeddings'])
                        elif 'texts' in data and 'embeddings' in data:
                            for text, embedding in zip(data['texts'], data['embeddings']):
                                embeddings_data.append({
                                    'content': text,
                                    'embedding': embedding,
                                    'source': pickle_file.name
                                })
                    elif isinstance(data, list):
                        # Handle list format
                        embeddings_data.extend(data)

                    print(f"Loaded {len(embeddings_data)} embeddings from {pickle_file.name}")

                except Exception as e:
                    print(f"Error loading {pickle_file}: {e}")

        # Try to load from CSV files
        csv_files = list(DATA_DIR.glob("*.csv")) + list(embeddings_path.glob("*.csv"))

        for csv_file in csv_files:
            try:
                import pandas as pd
                df = pd.read_csv(csv_file)

                if 'content' in df.columns or 'text' in df.columns:
                    content_col = 'content' if 'content' in df.columns else 'text'

                    for _, row in df.iterrows():
                        content = row[content_col]
                        source = csv_file.name
                        doc_type = 'unknown'

                        # Try to determine document type
                        if 'textbook' in source.lower():
                            doc_type = 'textbook'
                        elif 'qa' in source.lower() or 'question' in source.lower():
                            doc_type = 'qa'
                        elif 'medical' in source.lower():
                            doc_type = 'medical_text'

                        embeddings_data.append({
                            'content': content,
                            'embedding': None,  # Will be generated later
                            'source': source,
                            'doc_type': doc_type,
                            'meta_data': dict(row)
                        })

                    print(f"Loaded {len([d for d in embeddings_data if d['source'] == source])} documents from {csv_file.name}")

            except Exception as e:
                print(f"Error loading {csv_file}: {e}")

    except Exception as e:
        print(f"Error loading embeddings: {e}")

    print(f"Total documents loaded: {len(embeddings_data)}")
    return embeddings_data


def generate_embeddings_for_documents(documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Generate embeddings for documents that don't have them"""
    print("Generating embeddings for documents...")

    try:
        from sentence_transformers import SentenceTransformer

        print(f"Loading embedding model: {EMBEDDING_MODEL}")
        model = SentenceTransformer(EMBEDDING_MODEL)

        documents_with_embeddings = []

        for i, doc in enumerate(documents):
            if doc.get('embedding') is None:
                try:
                    # Generate embedding
                    embedding = model.encode(doc['content'], show_progress_bar=False)
                    doc['embedding'] = embedding
                    documents_with_embeddings.append(doc)

                    if (i + 1) % 100 == 0:
                        print(f"Generated embeddings for {i + 1}/{len(documents)} documents")

                except Exception as e:
                    print(f"Error generating embedding for document {i}: {e}")
            else:
                documents_with_embeddings.append(doc)

        print(f"Generated embeddings for {len(documents_with_embeddings)} documents")
        return documents_with_embeddings

    except Exception as e:
        print(f"Error loading embedding model: {e}")
        print("Skipping embedding generation, storing documents without embeddings")
        return documents


def import_to_database(documents: List[Dict[str, Any]]):
    """Import documents and embeddings into database"""
    print("Importing to database...")

    db = get_database_manager()

    success_count = 0
    error_count = 0

    for i, doc in enumerate(documents):
        try:
            # Add document to knowledge base
            document_id = db.add_document(
                content=doc['content'],
                source=doc.get('source', 'unknown'),
                doc_type=doc.get('doc_type', 'unknown'),
                chunk_id=doc.get('chunk_id'),
                meta_data=doc.get('metadata', {}),
                learning_source='initial'
            )

            # Add embedding if available
            if doc.get('embedding') is not None:
                embedding = np.array(doc['embedding'])
                db.add_embedding(
                    document_id=document_id,
                    embedding_vector=embedding,
                    model_name=EMBEDDING_MODEL
                )

            success_count += 1

            if (i + 1) % 100 == 0:
                print(f"Imported {i + 1}/{len(documents)} documents")

        except Exception as e:
            error_count += 1
            print(f"Error importing document {i}: {e}")

    print(f"Import complete: {success_count} successful, {error_count} errors")

    # Log learning activity
    db.log_learning_activity(
        learning_type='initial',
        documents_added=success_count,
        status='success' if error_count == 0 else 'partial',
        error_message=f"{error_count} errors during import" if error_count > 0 else None
    )


def main():
    """Main import process"""
    print("=" * 60)
    print("EMBEDDING IMPORT FOR CONTINUOUS LEARNING")
    print("=" * 60)

    # Load existing embeddings
    documents = load_existing_embeddings()

    if not documents:
        print("No documents to import. Exiting.")
        return

    # Generate embeddings for documents that don't have them
    documents_with_embeddings = generate_embeddings_for_documents(documents)

    # Import to database
    import_to_database(documents_with_embeddings)

    # Print statistics
    db = get_database_manager()
    stats = db.get_statistics()

    print("\n" + "=" * 60)
    print("IMPORT COMPLETE")
    print("=" * 60)
    print(f"Total documents in database: {stats['knowledge_base']['total_documents']}")
    print(f"Total embeddings in database: {stats['knowledge_base']['total_embeddings']}")
    print(f"Documents by type:")
    for doc_type, count in stats['knowledge_base'].get('documents_by_type', {}).items():
        print(f"  {doc_type}: {count}")

    print("\nDatabase is ready for continuous learning!")


if __name__ == "__main__":
    main()