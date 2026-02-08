import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
import chromadb
from chromadb.utils import embedding_functions

sys.path.insert(0, str(Path(__file__).parent))

from rag_pipeline import (
    classify_document, 
    ingest_documents, 
    answer_query,
    DATA_DIR,
    CHROMA_DB_PATH,
    EMBEDDING_MODEL
)

load_dotenv()

def run_tests():
    api_key = os.getenv("OPENAI_API_KEY")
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
    
    ingest_documents(collection)
    
    tests = [
        {
            "query": "How many days can I work remotely?",
            "expected_contains": ["3 days", "three days"],
            "should_not_contain": ["1 day", "fully remote", "unlimited"]
        },
        {
            "query": "What is the meal allowance?",
            "expected_contains": ["$50", "50 dollars"],
            "should_not_contain": ["$20", "$100"]
        },
        {
            "query": "Are there any plans to change the vacation policy?",
            "expected_contains": ["draft", "unlimited", "not yet", "proposed"],
            "should_not_contain": []
        }
    ]
    
    print("\n" + "="*60)
    print("TEST RESULTS")
    print("="*60)
    
    all_passed = True
    
    for i, test in enumerate(tests, 1):
        answer = answer_query(test["query"], collection, openai_client)
        answer_lower = answer.lower()
        
        found_expected = any(exp.lower() in answer_lower for exp in test["expected_contains"])
        found_forbidden = any(bad.lower() in answer_lower for bad in test["should_not_contain"])
        
        passed = found_expected and not found_forbidden
        all_passed = all_passed and passed
        
        status = "PASS" if passed else "FAIL"
        
        print(f"\nTest {i}: {status}")
        print(f"Query: {test['query']}")
        print(f"Answer: {answer[:200]}...")
        if not passed:
            print(f"Expected one of: {test['expected_contains']}")
            if found_forbidden:
                print(f"Found forbidden: {test['should_not_contain']}")
    
    print("\n" + "="*60)
    print(f"OVERALL: {'ALL TESTS PASSED' if all_passed else 'SOME TESTS FAILED'}")
    print("="*60)

if __name__ == "__main__":
    run_tests()
