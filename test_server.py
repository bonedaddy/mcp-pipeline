#!/usr/bin/env python3
"""Test script for the Summarize Memory MCP Server with Vector Database."""

import asyncio
import sys
import os
import tempfile

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Use a temporary database for testing
TEST_DB_PATH = tempfile.mktemp(suffix=".db", prefix="test_memory_")
os.environ["MEMORY_DB_PATH"] = TEST_DB_PATH


async def test_summarizer():
    """Test the Ollama summarizer."""
    from server import OllamaSummarizer

    print("=" * 50)
    print("Testing OllamaSummarizer...")
    print("=" * 50)

    summarizer = OllamaSummarizer()

    messages = [
        {'role': 'system', 'content': 'You are a helpful assistant.'},
        {'role': 'user', 'content': 'What is Python?'},
        {'role': 'assistant', 'content': 'Python is a high-level, interpreted programming language known for its simplicity and readability.'},
        {'role': 'user', 'content': 'What can I build with it?'},
        {'role': 'assistant', 'content': 'You can build web applications, data analysis tools, machine learning models, automation scripts, and much more.'},
    ]

    try:
        print(f"Connecting to Ollama at {summarizer.base_url}...")
        print(f"Using model: {summarizer.model}")
        summary = await summarizer.summarize(messages)
        print(f"\nSummary generated successfully!")
        print(f"Summary:\n{summary}")
        return True
    except Exception as e:
        print(f"\nError: {e}")
        return False


def test_vector_storage():
    """Test the vector memory storage."""
    from server import VectorMemoryStorage, get_vector_db
    import uuid

    print("\n" + "=" * 50)
    print("Testing VectorMemoryStorage...")
    print("=" * 50)

    storage = VectorMemoryStorage()

    try:
        # Test save
        print(f"Saving to vector database at {storage.db_path}...")
        conversation_id = str(uuid.uuid4())

        doc_id = storage.save_summary(
            summary="The user asked about Python programming. We discussed what Python is and its applications including web development, data analysis, and machine learning.",
            conversation_id=conversation_id,
            metadata={"tags": ["python", "programming"], "message_count": 5},
        )
        print(f"Save successful! Doc ID: {doc_id}")

        # Save another summary for search testing
        storage.save_summary(
            summary="We discussed JavaScript frameworks including React, Vue, and Angular for building modern web applications.",
            conversation_id=str(uuid.uuid4()),
            metadata={"tags": ["javascript", "web"], "message_count": 3},
        )
        print("Second summary saved!")

        # Test similarity search
        print("\nTesting similarity search for 'machine learning'...")
        results = storage.search_similar("machine learning", top_k=2)
        if results:
            print(f"Found {len(results)} results:")
            for i, r in enumerate(results, 1):
                score = r.get('similarity_score', 'N/A')
                print(f"  {i}. Score: {score}")
                print(f"     Summary: {r['summary'][:100]}...")
        else:
            print("No results found (this might be expected for a fresh database)")

        # Test recent summaries
        print("\nTesting get recent summaries...")
        recent = storage.get_recent_summaries(limit=5)
        print(f"Found {len(recent)} recent summaries")

        return True
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_embeddings():
    """Test the embeddings model."""
    print("\n" + "=" * 50)
    print("Testing Embeddings Model...")
    print("=" * 50)

    try:
        from server import get_embeddings_model

        print("Loading embeddings model...")
        embeddings = get_embeddings_model()
        print(f"Model loaded: {embeddings}")

        # Test embedding generation
        test_text = "This is a test sentence for embedding."
        print(f"Generating embedding for: '{test_text}'")
        embedding = embeddings.embed_query(test_text)
        print(f"Embedding dimension: {len(embedding)}")
        print(f"First 5 values: {embedding[:5]}")

        return True
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_import():
    """Test MCP server imports."""
    print("\n" + "=" * 50)
    print("Testing MCP Server Imports...")
    print("=" * 50)

    try:
        from server import app, list_tools, call_tool, VectorMemoryStorage
        print("All imports successful!")
        print(f"Server name: {app.name}")
        print(f"Storage class: {VectorMemoryStorage}")
        return True
    except Exception as e:
        print(f"\nImport error: {e}")
        import traceback
        traceback.print_exc()
        return False


def cleanup():
    """Clean up test database."""
    import glob

    print("\n" + "=" * 50)
    print("Cleaning up test files...")
    print("=" * 50)

    # Remove test database files
    for f in glob.glob(TEST_DB_PATH + "*"):
        try:
            os.remove(f)
            print(f"Removed: {f}")
        except Exception as e:
            print(f"Could not remove {f}: {e}")


async def main():
    """Run all tests."""
    print("\nSummarize Memory MCP Server - Test Suite (Vector DB)")
    print("=" * 50)
    print(f"Test database: {TEST_DB_PATH}")

    results = []

    # Test imports
    results.append(("Imports", test_import()))

    # Test embeddings (requires Ollama running)
    results.append(("Embeddings", test_embeddings()))

    # Test vector storage (requires embeddings to work)
    results.append(("Vector Storage", test_vector_storage()))

    # Test summarizer (requires Ollama running)
    results.append(("Summarizer", await test_summarizer()))

    # Summary
    print("\n" + "=" * 50)
    print("TEST RESULTS")
    print("=" * 50)
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")

    all_passed = all(r[1] for r in results)
    print("=" * 50)
    print(f"Overall: {'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")

    # Cleanup
    cleanup()

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
