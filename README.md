# NebulaCorp Policy Q&A - Intelligent RAG

A RAG system that handles conflicting, outdated, and draft documents intelligently.

## Quick Start

```bash
# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Add your OpenAI API key to .env
echo "OPENAI_API_KEY=sk-your-key" > .env

# Run the demo
python rag_pipeline.py
```

---

## Part 1: How the RAG Handles Draft/Conflict Logic

### The Problem

Standard vector search retrieves based on semantic similarity, not business validity. If someone asks "What's our remote work policy?", a naive RAG might return:
- The 2023 active policy (correct)
- The 2020 old policy (wrong - superseded)
- A draft proposal (wrong - not yet effective)

All three are semantically similar to the query. The RAG doesn't "know" which one matters.

### My Approach: Metadata + Prompt Engineering

I went with a soft-filtering approach rather than hard-filtering at retrieval time. Here's why:

1. **Document Classification**: When ingesting documents, I parse filenames and content to extract metadata:
   - `status`: active / inactive / draft
   - `version`: v1, v2, v3...
   - `year`: 2020, 2023, etc.

   The classification logic looks for signals like:
   - `[DRAFT` in content -> draft
   - `supersedes all previous` -> active
   - Older year without supersedes -> inactive

2. **Context Enrichment**: I prepend a status header to each chunk:
   ```
   [POLICY STATUS: ACTIVE]
   remote_work_policy: Employees are allowed to work remotely 3 days...
   ```
   This ensures the LLM "sees" the validity inline, even if it ignores metadata.

3. **Retrieval Strategy**: I fetch all potentially relevant documents (top 3), not just the "best" one. This gives the LLM enough context to handle edge cases.

4. **Prompt-Based Reasoning**: The system prompt contains explicit rules about when to use active vs draft vs old policies.

### Why Not Hard-Filter at Retrieval?

I considered using ChromaDB's `where` clause to filter by `status=active` at query time. I rejected this because:

- If someone asks "Are there any plans to change the vacation policy?", we need the draft document. Hard-filtering would exclude it.
- The LLM can reason about user intent. "What was our old policy?" should return the inactive one.

The tradeoff is slightly higher token usage (we send all 3 docs), but for a small corpus this is fine. In a larger system, I'd add query classification before retrieval to decide whether to include drafts.

### Test Results

| Query | Expected | Actual |
|-------|----------|--------|
| "How many days can I work remotely?" | 3 days (v2) | 3 days, cites policy_v2_2023.txt |
| "What is the meal allowance?" | $50 (v2) | $50, cites policy_v2_2023.txt |
| "Are there any plans to change the vacation policy?" | Mention draft | References draft, clarifies not effective |

---

## Part 2: The Hospital Architect

### Question 1: Clarifying Questions

Before writing any code, I'd ask:

1. **"What's the cache policy for search results?"**
   
   Hitting sub-100ms on 10M papers is aggressive. If queries repeat (e.g., "COVID-19 treatment protocol"), caching is the cheapest win. I need to know expected cache hit rate and TTL constraints.

2. **"Can we use BM25/keyword search for the 70% simple queries?"**
   
   The 70/30 split is a big hint. If 70% are "simple keyword lookups", we might not need vector search for those at all. Elasticsearch is roughly 10x cheaper and faster than embedding-based retrieval. I want to confirm this isn't a hard requirement for semantic search across all queries.

3. **"Is the PHI constraint about storage only, or does it include ephemeral processing?"**
   
   "Never store PHI in Vector DB" leaves room for interpretation. Can we process PHI in RAM during query time (ephemeral)? Send to a BAA-compliant LLM endpoint (like Azure OpenAI with HIPAA)? This changes the architecture significantly.

### Question 2: Architecture Options

I'd propose three architectures. I'd pick Option A.

#### Option A: The Hybrid Router (Recommended)

```
                    +-------------------+
                    |   Query Enters    |
                    +---------+---------+
                              |
                    +---------v---------+
                    |  Fast Classifier  |  (0.5ms, local regex + small model)
                    |  "Simple or       |
                    |   complex?"       |
                    +---------+---------+
                              |
              +---------------+---------------+
              |                               |
    +---------v---------+           +---------v---------+
    |  Simple (70%)     |           |  Complex (30%)    |
    |  Elasticsearch    |           |  Vector DB        |
    |  BM25 keyword     |           |  (Milvus/Qdrant)  |
    |  <20ms            |           |  + Local Embeddings|
    +---------+---------+           |  <80ms            |
              |                     +---------+---------+
              +---------------+---------------+
                              |
                    +---------v---------+
                    |  Response Cache   |  (Redis, semantic)
                    +---------+---------+
                              |
                    +---------v---------+
                    |  LLM (if needed)  |  (gpt-4o-mini for cost)
                    +-------------------+
```

**Optimizes for**: Cost + Speed

**Why pick it**: By routing 70% of traffic to cheap BM25, we save the expensive vector + LLM budget for the complex 30%. Elasticsearch is battle-tested at hospital scale. Aligns perfectly with the stated usage distribution.

#### Option B: The Aggressive Cache Layer

```
Query -> Semantic Cache (Redis) -> [HIT] -> Return
                                -> [MISS] -> Full RAG Pipeline
```

**Optimizes for**: Latency

**Why not**: Medical queries are subtle. "Treatment for X in children" vs "in adults" might be semantically close but clinically different. Risk of serving cached wrong answers is too high in healthcare.

#### Option C: Knowledge Graph (RAG-Graph)

Pre-process 10M papers into a Neo4j graph: `(Disease)-[TREATS]->(Drug)`, `(Paper)-[CITES]->(Paper)`.

**Optimizes for**: Reasoning accuracy (multi-hop queries).

**Why not**: 
- Building a medical knowledge graph is a multi-month project, not just an architecture choice.
- Graph traversals can easily exceed 100ms if not heavily optimized.
- Overkill for "70% simple lookups".

### Question 3: Privacy Engineering (PHI)

The constraint: "Never store PHI in the Vector DB", but 40% of queries contain patient context.

#### Solution 1: PII Scrubber Pipeline

**Mechanism**:
```python
raw_query = "Treatment for 50yo male John Doe with diabetes"
scrubbed = presidio.anonymize(raw_query)
# Result: "Treatment for <AGE> <GENDER> <NAME> with diabetes"
```

Only the scrubbed text hits the Vector DB. The original PHI stays in ephemeral memory.

**Failure Mode**: Context loss. "50yo" might be clinically significant (geriatric protocols differ from pediatric). Replacing it with `<AGE>` loses retrieval signal. The search might return papers about children.

**Mitigation**: Use a medical-aware NER that categorizes age into buckets: `<AGE_MIDDLE_ADULT>`, `<AGE_ELDERLY>`.

#### Solution 2: Split-Query Architecture

**Mechanism**:
1. Extract non-PHI keywords: "Treatment", "diabetes", "hypertension"
2. Search Vector DB with only these keywords
3. Retrieve candidate documents
4. In the LLM context window (ephemeral), re-inject PHI: "The patient is a 50yo male. Given these papers about diabetes, what's relevant?"

**Failure Mode**: Retrieval miss. If the best paper is titled "Middle-Aged Male Diabetes Outcomes", we won't find it because "50yo male" was stripped from the search query.

**Mitigation**: Use a two-stage retrieval. First pass is keyword-only, second pass uses the LLM to re-rank with full PHI context.

### Question 4: Strategies to AVOID for sub-100ms Latency

1. **Iterative/Agentic RAG (ReAct, multi-step reasoning)**
   
   These require multiple sequential LLM calls: "Think" -> "Search" -> "Think" -> "Search". A single OpenAI call is 500ms-2s. Looping is impossible under 100ms. Save agent loops for async "deep research" features, not P95 search.

2. **Remote Embedding APIs (OpenAI, Cohere)**
   
   Network latency to an external API is 50-200ms alone. For sub-100ms total, we need local embeddings. Use a quantized ONNX model (e.g., `gte-base` or `bge-small`) running on the same machine as the vector DB.

3. **Naive Top-K with Large K**
   
   Fetching top-100 results and sending them all to the LLM: slow retrieval, slow LLM inference on huge context, expensive. Keep K small (5-10) and use re-ranking only when necessary.

4. **Cross-Encoder Re-Ranking on All Results**
   
   Cross-encoders are accurate but slow (around 50ms per document pair). Running on 100 results = 5 seconds. If you need re-ranking, do it on a small shortlist (top 10 from vector search).

### Question 5: Debugging Checklist for 500ms Latency Spike

Latency spiked from expected sub-100ms to 500ms. Here's my checklist:

1. **Trace the request with distributed tracing (OpenTelemetry/Jaeger)**
   
   Which segment is slow? Is it embedding (should be around 10ms local), vector search (around 20ms), LLM call (around 500ms)? Most likely the LLM call is the culprit if using a remote API. If it's the vector DB, proceed to step 2.

2. **Check for cold starts / container spin-up**
   
   Are we on serverless (Lambda, Cloud Run)? Did the container cold-start? Check CloudWatch/GCP logs for "init" duration. Mitigation: provisioned concurrency or keep-alive pings.

3. **Inspect the retrieved payload size**
   
   Did retrieval return 50 documents instead of 5? Large payloads slow down:
   - Network transfer
   - JSON deserialization
   - LLM context window (more tokens = slower inference)
   
   Check `n_results` parameter and document sizes.

4. **Check vector DB metrics: queue depth, lock contention**
   
   Is the DB handling concurrent writes while we're reading? Is there a query queue piling up? Check Milvus/Qdrant/Chroma metrics for:
   - Query queue length
   - Connection pool exhaustion
   - Memory pressure (swapping to disk)

5. **Check external dependency health**
   
   Is the OpenAI API having an outage? Is there network degradation?
   - Ping `api.openai.com`, check status page
   - Check internal metrics for LLM response times
   - If network: check DNS resolution time, TCP handshake duration
   
   Mitigation: circuit breaker + fallback to a local model (e.g., Llama) for degraded mode.

---

## Project Structure

```
.
├── data/
│   ├── policy_v1_2020.txt        # Old policy (inactive)
│   ├── policy_v2_2023.txt        # Current policy (active)
│   └── policy_future_DRAFT_v3.txt # Draft policy (not yet effective)
├── rag_pipeline.py               # Main RAG implementation
├── test_rag.py                   # Test runner
├── requirements.txt              # Python dependencies
├── .env                          # API keys (not committed)
└── README.md                     # This file
```

## Assumptions

1. Documents are small enough to not require chunking (each policy file is a single chunk).
2. The "active" policy is identified by the phrase "Supersedes all previous versions".
3. A cold start (re-ingesting documents) is acceptable for this demo. In production, I'd persist the vector DB.
4. Using `gpt-4o-mini` for cost efficiency while maintaining quality.
