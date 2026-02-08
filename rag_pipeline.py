import os
import re
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import chromadb
from chromadb.utils import embedding_functions

load_dotenv()

DATA_DIR = Path(__file__).parent / "data"
CHROMA_DB_PATH = Path(__file__).parent / ".chroma_db"
EMBEDDING_MODEL = "text-embedding-3-small"


def classify_document(filename: str, content: str) -> dict:
    """Extracts metadata from filename and content to determine policy status."""
    metadata = {
        "source_file": filename,
        "status": "unknown",
        "version": "unknown",
        "year": 0,
    }

    if "DRAFT" in filename.upper() or "[DRAFT" in content.upper():
        metadata["status"] = "draft"
    elif "supersedes" in content.lower():
        metadata["status"] = "active"
    else:
        metadata["status"] = "inactive"

    version_match = re.search(r'v(\d+)', filename, re.IGNORECASE)
    if version_match:
        metadata["version"] = f"v{version_match.group(1)}"

    year_match = re.search(r'(20\d{2})', filename)
    if year_match:
        metadata["year"] = int(year_match.group(1))

    return metadata


def ingest_documents(collection):
    """Load policy documents, classify them, and add to vector store."""
    documents = []
    metadatas = []
    ids = []

    for filepath in DATA_DIR.glob("*.txt"):
        content = filepath.read_text(encoding="utf-8")
        metadata = classify_document(filepath.name, content)

        status_header = f"[POLICY STATUS: {metadata['status'].upper()}]\n"
        enriched_content = status_header + content

        documents.append(enriched_content)
        metadatas.append(metadata)
        ids.append(filepath.stem)

        print(f"  Ingested: {filepath.name} -> status={metadata['status']}, version={metadata['version']}")

    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )

    return len(documents)


def build_rag_context(results: dict) -> str:
    """Formats retrieved documents into context string for LLM."""
    context_parts = []

    for i, (doc, meta) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
        context_parts.append(
            f"--- Document {i+1} ---\n"
            f"Source: {meta['source_file']}\n"
            f"Status: {meta['status']}\n"
            f"Version: {meta['version']}\n"
            f"Year: {meta['year']}\n"
            f"Content:\n{doc}\n"
        )

    return "\n".join(context_parts)


def get_system_prompt() -> str:
    """System prompt that teaches validity-aware reasoning."""
    return """You are an internal HR assistant for NebulaCorp. Your job is to answer employee questions about company policies.

IMPORTANT - Policy Validity Rules:
1. ACTIVE policies are currently in effect. Use these for standard questions.
2. INACTIVE policies are old versions that have been superseded. Do NOT use these unless the user specifically asks about historical policies.
3. DRAFT policies are proposals that are NOT YET in effect. Only mention these if the user asks about upcoming changes or future plans.

When answering:
- Always cite which document you used (the source file).
- If there are multiple versions, explain that you're using the current active policy.
- If asked about future plans or upcoming changes, you MAY reference draft policies, but clearly state they are not yet effective.
- Be concise and direct. Employees want quick answers."""


def answer_query(query: str, collection, client: OpenAI) -> str:
    """Main RAG loop: retrieve, build context, generate answer."""
    results = collection.query(
        query_texts=[query],
        n_results=3,
        include=["documents", "metadatas"]
    )

    context = build_rag_context(results)

    messages = [
        {"role": "system", "content": get_system_prompt()},
        {"role": "user", "content": f"Context documents:\n{context}\n\n---\nEmployee Question: {query}"}
    ]

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0.1
    )

    return response.choices[0].message.content


def main():
    print("=" * 60)
    print("NebulaCorp Policy Q&A - Intelligent RAG Demo")
    print("=" * 60)

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found in .env file")

    openai_client = OpenAI(api_key=api_key)

    openai_ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key=api_key,
        model_name=EMBEDDING_MODEL
    )

    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))

    try:
        chroma_client.delete_collection("nebulacorp_policies")
    except:
        pass

    collection = chroma_client.create_collection(
        name="nebulacorp_policies",
        embedding_function=openai_ef
    )

    print("\n[Step 1] Ingesting policy documents...")
    doc_count = ingest_documents(collection)
    print(f"  Total documents ingested: {doc_count}")

    test_queries = [
        "How many days can I work remotely?",
        "What is the meal allowance?",
        "Are there any plans to change the vacation policy?",
    ]

    print("\n[Step 2] Running test queries...\n")

    for query in test_queries:
        print("-" * 50)
        print(f"Q: {query}")
        print("-" * 50)
        answer = answer_query(query, collection, openai_client)
        print(f"A: {answer}\n")


if __name__ == "__main__":
    main()
