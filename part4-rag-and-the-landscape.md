# Vector Databases, From Scratch — Part 4: RAG, the Landscape, and Production Hygiene

*Final post in a four-part series. [Part 1](part1-embeddings-and-cosine-similarity.md) covered embeddings and cosine similarity, [Part 2](part2-from-words-to-sentences.md) covered sentence-transformers and how to pick a model, and [Part 3](part3-chromadb-hands-on.md) walked through ChromaDB end-to-end with the car-reviews dataset. This post connects everything to an LLM (the canonical RAG pattern), surveys how ChromaDB compares to its main competitors, and closes with the production checklist I wish I'd had on day one.*

---

## What we have, what we don't

At the end of Part 3, we had a Chroma collection containing several thousand 2017-vehicle car reviews, indexed with the asymmetric `multi-qa-MiniLM-L6-cos-v1` embedding model, queryable by free-text plus structured metadata filters. That's already useful — it powers "find similar reviews," "show me reviews like this one," "find duplicate complaints across vehicle models." Real product features.

What it isn't is the thing most people in 2026 mean when they say "I'm building on top of a vector database." That thing is **RAG** — Retrieval-Augmented Generation. The shape is:

> User asks a free-form question. Some retrieval mechanism finds the most relevant documents from your corpus. Those documents are stuffed into the LLM's prompt as grounded context. The LLM generates an answer, ideally citing the retrieved chunks.

The pattern was introduced in [Lewis et al.'s 2020 NeurIPS paper](https://arxiv.org/abs/2005.11401), which paired a BART seq2seq generator with a Dense Passage Retriever over Wikipedia and showed measurable reductions in hallucination on open-domain QA. The 2026 production form is conceptually identical — the parts have just gotten better. [Pinecone has a clean primer on the pattern](https://www.pinecone.io/learn/retrieval-augmented-generation/) if you want a vendor-neutral reference.

```mermaid
flowchart LR
    U[User question] --> E1[Embed query]
    E1 --> V[(Vector DB<br/>+ metadata filter)]
    V --> R[Top-k chunks]
    R --> P[Prompt template:<br/>system + context + question]
    P --> L[LLM]
    L --> A[Grounded answer<br/>+ optional citations]
```

Every interesting RAG decision lives in one of those boxes: which embedding model, what filters, what k, what chunking, what prompt template, which LLM, whether to add a reranker between retrieval and generation. I'll cover all of these, but the easiest way to internalize them is to build the smallest possible RAG loop end-to-end and then add complexity.

---

## The smallest RAG loop you can write

Here's the minimum: take a user question, retrieve the top-k relevant car reviews from the Chroma collection we built in Part 3, stuff them into a system prompt, and ask Gemini to answer.

```python
import os
import json
import chromadb
from chromadb.utils import embedding_functions
from google import genai
from google.genai import types

os.environ["TOKENIZERS_PARALLELISM"] = "false"

CHROMA_PATH = "car_review_embeddings"
EMBEDDING_FUNC_NAME = "multi-qa-MiniLM-L6-cos-v1"
COLLECTION_NAME = "car_reviews"

with open("config.json") as f:
    config_data = json.load(f)

gemini = genai.Client(api_key=config_data["gemini-secret-key"])

client = chromadb.PersistentClient(CHROMA_PATH)
embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBEDDING_FUNC_NAME
)
collection = client.get_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_func,
)

CONTEXT_TEMPLATE = """
You are a customer success employee at a large car dealership.
Use ONLY the following car reviews to answer the question.
If the reviews don't contain the answer, say so.

Reviews:
{reviews}
""".strip()

def answer(question: str, k: int = 10, min_rating: float = 4.0) -> str:
    retrieved = collection.query(
        query_texts=[question],
        n_results=k,
        include=["documents"],
        where={"Rating": {"$gte": min_rating}},
    )
    reviews_str = "\n---\n".join(retrieved["documents"][0])

    response = gemini.models.generate_content(
        model="gemini-2.5-flash",
        config=types.GenerateContentConfig(
            system_instruction=CONTEXT_TEMPLATE.format(reviews=reviews_str),
        ),
        contents=question,
    )
    return response.text


print(answer(
    "What's the key to great customer satisfaction "
    "based on detailed positive reviews?"
))
```

Run that against the collection from Part 3 and you'll get back a paragraph that draws on actual review content — value, reliability, smooth ride, attentive service — rather than the LLM's pretrained generalities about "what makes customers happy." The retrieved context is doing real work.

There are two things in this snippet that distinguish a hobbyist RAG loop from a production one, and both are deceptively small.

**The "ONLY" in the prompt.** Without it, the LLM will happily blend retrieved evidence with its parametric knowledge, which defeats half the point of RAG. The instruction to refuse when the context doesn't contain the answer is what gets you *grounded* answers — answers whose claims trace back to documents you control.

**The `min_rating` filter on retrieval.** When the question is about *positive* reviews, we pre-filter to ratings ≥ 4 in the structured `where` clause *before* the vector search runs. This is the metadata-filtering point from Part 3 paying off: you can't reliably get the LLM to ignore irrelevant context, but you can keep irrelevant context out of the prompt in the first place. It's almost always the highest-leverage thing you can do for retrieval quality.

For the inverse query — "which poor reviews have the worst implications about our dealership?" — you'd flip the filter to `{"Rating": {"$lte": 2}}` and the same loop produces a useful triage of the company's most damaging customer complaints. Same code, different filter.

---

## RAG decisions worth thinking about

The toy loop above will get you 80% of the way to a working RAG system on a small corpus. The remaining 20% is where most teams lose six months. The decisions, in roughly the order they bite:

**Chunk size and overlap.** I covered this in Part 2; it's worth restating because it's the single highest-leverage tuning knob in a RAG system. Embedding a 50,000-token document as one vector throws away most of the signal. Embedding sentence-by-sentence loses too much context. The sweet spot for most prose corpora is 200–500 tokens per chunk with 50–100 tokens of overlap. [Pinecone's chunking strategies guide](https://www.pinecone.io/learn/chunking-strategies/) is a good practical walkthrough.

**`k` — how many chunks to retrieve.** Too few and you miss relevant context. Too many and you blow your prompt budget and dilute the signal with marginally-relevant chunks. A reasonable default is k=5 for tight focused questions, k=10–20 for exploratory ones, with a reranker in between (more on rerankers in a moment).

**The reranker stage.** This is the part of the production stack that tutorials skip. After your initial vector retrieval pulls back the top-50 candidates, run a **cross-encoder** model that scores each (query, candidate) pair *jointly* — concatenating the two and running a full forward pass per pair, instead of comparing independent embeddings — and re-sort by that score. Cross-encoders aren't necessarily smaller than the bi-encoder you used for retrieval; they're slower per pair because nothing can be precomputed, which is why they only make sense on a shortlist. Take the top-5 or top-10 from the rerank. Cohere Rerank, BGE Reranker, and the sentence-transformers cross-encoders all work. Adding a reranker is the single biggest quality jump I've ever seen from a one-line code change. [Anthropic's "Contextual Retrieval" post](https://www.anthropic.com/news/contextual-retrieval) is a recent variant that goes further by re-embedding with a generated context prefix per chunk.

**Hybrid retrieval.** Pure dense vector search misses exact-match queries — product SKUs, error codes, proper nouns. Combining vector search with classic BM25 lexical scoring (and merging the result lists with a Reciprocal Rank Fusion or similar) consistently beats either alone. Weaviate and Elastic ship this out of the box; in Chroma you currently roll it yourself.

**Prompt assembly.** "Stuff the chunks into the system prompt" is the simplest pattern but not the only one. For long contexts, prepend a per-chunk header (`[source: review_id=12345, rating=5]`) so the model can produce citations. For multi-turn conversations, decide whether to re-retrieve on every turn or carry retrieved context across turns. For sensitive applications, use the model's tool-calling to make retrieval an explicit step the model invokes rather than a fait accompli.

**Evaluation.** This deserves its own post, but the short version: build a small set of (question, ideal-answer, ideal-source-chunks) triples by hand, and measure your RAG system's outputs against them every time you change anything. [LlamaIndex has solid docs on RAG evaluation](https://docs.llamaindex.ai/en/stable/optimizing/evaluation/evaluation/), and [Weaviate's "Why is my RAG not working?" post](https://weaviate.io/blog/rag-evaluation) is an honest field guide. Without a labeled eval set, you cannot distinguish a real improvement from a sympathetic improvement on the three queries you happened to test.

---

## The vector DB landscape, briefly and opinionatedly

I've used Chroma throughout this series because it's the easiest entry point. It's not necessarily the right choice for production at scale. Here's how I'd map the options as of early 2026.

```mermaid
flowchart TD
    Start{What's your situation?} --> A[Prototype or<br/>small/medium app]
    Start --> B[High scale, want<br/>zero ops]
    Start --> C[Self-hosted, very<br/>high throughput]
    Start --> D[Already on Postgres,<br/>vectors as a side feature]
    Start --> E[Need multi-modal<br/>or hybrid search]

    A --> CH[ChromaDB<br/>or Qdrant local]
    B --> P[Pinecone]
    C --> Q[Qdrant]
    D --> PG[pgvector]
    E --> W[Weaviate]
```

**[ChromaDB](https://github.com/chroma-core/chroma)** — Apache-2.0. Single-machine library that opens files. Tiny API. Default for tutorials and prototypes. Ships an `HttpClient` and Chroma Cloud for when you outgrow single-node. Pick it when you want vectors *now* and don't want to think about deployment.

**[Pinecone](https://www.pinecone.io/product/)** — Closed-source SaaS. Differentiator is true serverless: scale-to-zero, automatic sharding, separation of storage and compute, no index management. Pick it when you don't want to operate anything and you're willing to pay for that. The "managed Postgres of vector DBs," roughly.

**[Weaviate](https://weaviate.io/developers/weaviate)** — BSD-3 open source with optional Weaviate Cloud. Differentiator is built-in modules for multi-modal embeddings (text + images), hybrid BM25 + vector search via a GraphQL API, and a generative-search module that wires the LLM call directly into the database query. Pick it when your queries need lexical + dense hybrid retrieval out of the box.

**[Qdrant](https://qdrant.tech/documentation/)** — Apache-2.0, written in Rust. Differentiator is raw throughput on filtered search and a rich payload-filter language, plus first-class scalar/product/binary quantization for memory savings on huge collections. Pick it when you're self-hosting at scale and need to squeeze the box.

**[pgvector](https://github.com/pgvector/pgvector)** — Postgres extension under the PostgreSQL License. Adds a `vector` column type with IVFFlat and HNSW indexes. Pick it when your vectors need to live next to your existing relational data, you don't want to operate a second system, and your scale fits in Postgres's typical envelope.

**[Milvus](https://milvus.io/docs)** — Apache-2.0, Linux Foundation AI & Data project. Distributed cluster-native architecture with optional GPU indexes. Pick it when you have billion-scale vectors and a platform team that can run a real distributed system.

The honest framing: *the database is the smallest decision in your RAG stack*. Embedding model, chunking, prompt design, and reranker matter much more for end-to-end quality. The right database is whichever one keeps your team focused on those higher-leverage problems instead of on operating the database.

---

## The production checklist

If I were standing up a real RAG system tomorrow, this is the list I'd run through before calling it shippable. Half of these are direct consequences of anti-patterns I've watched teams hit.

**Embedding pipeline**
- The embedding model name and version are pinned in code (no implicit "latest").
- The model identifier is stored as collection metadata so query-side and index-side can be asserted to match.
- A documented re-embedding script exists and has been run end-to-end at least once on a non-trivial corpus.
- Chunking strategy is sentence-aware, with overlap, and was chosen by measuring recall on a labeled set rather than guessed.

**Retrieval**
- The collection's distance metric is explicitly set (don't accept the default and discover a year later it's squared L2).
- Metadata fields you actually filter on are populated and queryable. Pre-filtering reduces blast radius more than post-filtering ever will.
- You have a labeled eval set and you measure recall@k after every change.
- A reranker is in place, or you have a documented reason for not having one.

**LLM and prompt**
- The system prompt instructs the model to use ONLY the provided context and to refuse when context is insufficient.
- Retrieved chunks include enough metadata in the prompt that the model can cite sources.
- The prompt template is version-controlled. Treat it as code, not config.
- You measure end-to-end quality (does the answer answer the question?) separately from retrieval quality (did the right chunks come back?). A good answer from bad retrieval is a coin flip, not a system.

**Operational**
- Vector DB backups exist and have been restored at least once.
- Embedding API costs are monitored — a runaway re-embedding job can produce a five-figure bill overnight.
- You have a kill switch for the LLM call — if Gemini/OpenAI is down, your system degrades gracefully instead of returning 500s.
- Logs capture (query, retrieved IDs, distance scores, final answer) so you can debug bad outputs after the fact.

---

## The anti-patterns, consolidated

A summary of every failure mode I've named in this series, in one place, because they're worth re-reading.

| # | Anti-pattern | Why it bites | Fix |
|---|--------------|--------------|-----|
| 1 | Treating cosine score as confidence | Scores are uncalibrated and corpus-relative; a 0.8 in one model is a 0.5 in another | Rank, don't threshold. If you must threshold, calibrate per corpus on a labeled set. |
| 2 | **Embedding-model drift** | Vectors are only comparable within one model+version; mixing silently destroys recall | Pin the model, store its identity in collection metadata, treat re-embedding as a migration. |
| 3 | Naive fixed-width chunking | Splits sentences, loses context across boundaries, kills recall | Sentence-aware chunking with 50–100 token overlap; consider semantic / structure-aware splitters. |
| 4 | Ignoring metadata filters | Returns "topically near" but contextually wrong chunks | Pre-filter on the structured fields you have. It's the highest-leverage retrieval lever. |
| 5 | Defaulting on `hnsw:space` | The default is L2, distance numbers look unfamiliar, and you can't change it without rebuilding | Set `hnsw:space` explicitly at collection creation. |
| 6 | Loading the wrong embedding function on `get_collection` | Same as drift, but in the same codebase | Define the embedding function in one place and import it everywhere. |
| 7 | One-at-a-time `add()` calls | Defeats the embedding model's batch vectorization; ~10x slower | Batch in groups of 100–500. |
| 8 | No reranker | Top-k from pure dense retrieval is noisier than (vector top-50 → cross-encoder rerank top-5) | Add Cohere Rerank, BGE Reranker, or a sentence-transformers cross-encoder. |
| 9 | No labeled eval set | You can't distinguish a real improvement from a sympathetic one | Build 50–200 (question, ideal answer, ideal sources) triples by hand. Measure on every change. |
| 10 | LLM allowed to use parametric knowledge | Defeats grounding; makes hallucinations indistinguishable from real answers | "Use ONLY the following context. If the context doesn't contain the answer, say so." |

---

## Closing thoughts

If you've followed all four parts of this series, you now know:

- What an embedding is and why cosine similarity is the right way to compare two of them.
- How sentence-transformers turn arbitrary text into useful vectors, and how to choose between models.
- How to build, query, and filter a real Chroma collection over a non-trivial dataset.
- How to wire that collection into an LLM as a retrieval-augmented generation loop.
- The two-dozen ways production teams break this pattern, and the cheapest fixes for each.

That's most of what you need to ship a real semantic-search or RAG feature. The pieces I deliberately didn't cover — fine-tuning your own embedding model, multi-tenant index design, GPU-accelerated ANN, agentic retrieval where the LLM decides when to retrieve — are the next layer up, and almost none of it is worth building until you've shipped the basic pattern and watched it succeed and fail on real users for a few months.

The technology in this space moves fast, but the underlying ideas — vectors as semantic representations, approximate nearest neighbors as a sublinear search primitive, retrieval as a way to ground generation in real evidence — are stable enough that the time invested in understanding them pays off across whichever specific tools survive the next round of consolidation.

Thanks for reading. The code from all four posts lives in [my vector-databases repo](https://github.com/anandtopu/vector-databases).

— anand
