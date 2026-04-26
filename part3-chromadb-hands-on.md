# Vector Databases, From Scratch — Part 3: ChromaDB, Hands-On

*Part 3 of a four-part series. [Part 1](part1-embeddings-and-cosine-similarity.md) covered embeddings and cosine similarity; [Part 2](part2-from-words-to-sentences.md) made the leap from word vectors to sentence and document vectors. This post is where we stop hand-rolling math and use a real vector database. By the end we'll have indexed several thousand car reviews and run a metadata-filtered semantic search over them in about thirty lines of code.*

---

## Why a database, not a NumPy array

At the end of Part 2 we had everything we needed in principle: a function that turns text into a 384-dim unit vector, and a similarity primitive that ranks vectors against a query. Why not just keep all the embeddings in a NumPy array, write a five-line `find_top_k` function, and call it done?

For ten documents, that's exactly what you should do. For a hundred thousand, the wheels start coming off in four predictable ways:

1. **Search latency.** A brute-force scan of N vectors is O(N · d) per query. At 100K documents × 384 dimensions, that's 38 million floating-point multiplications *per query*. At a million documents, you're paying 100ms+ per lookup before you've done anything useful.
2. **Persistence.** Every restart re-embeds your whole corpus, which is slow and expensive (especially if you're paying per-token to a hosted embedding API).
3. **Concurrent writes.** The moment you have a background indexer adding documents while a request handler queries them, you're reinventing locking and consistency.
4. **Filtering.** "Find me reviews about engine performance" is one query. "Find me reviews about engine performance, but only for 2017 Toyotas with rating ≥ 4" is the query you actually need to answer. Pure vector search has no concept of structured filters.

A vector database solves all four. ChromaDB ([Apache-2.0](https://github.com/chroma-core/chroma), maintained by Chroma Inc.) is the one I'll use throughout this post because it's the easiest one to reach for in a Python project — `pip install chromadb`, no separate server process required, persists to a single directory on disk, and the API is small enough to fit in your head.

```mermaid
flowchart TD
    A[Your Python code] --> B[chromadb.PersistentClient<br/>path=&quot;./chroma_data&quot;]
    B --> C[Collection<br/>&quot;car_reviews&quot;]
    C --> D[Embedding function<br/>SentenceTransformer]
    C --> E[HNSW index<br/>hnsw:space = cosine]
    C --> F[Document store<br/>+ metadata]
    E --> G[(SQLite + binary<br/>HNSW files on disk)]
    F --> G
```

That's the architecture in one picture. A `PersistentClient` points at a directory. The directory contains one or more **collections**. Each collection bundles four things: the documents themselves, an HNSW index over their embeddings, the per-document metadata, and a configured embedding function that knows how to convert raw text to vectors. Everything underneath is SQLite plus a few binary files for the index. There's no server, no Docker container, no separate process — Chroma is a library that opens files.

I'll come back to HNSW in a minute. First, let's actually use the thing.

---

## Hello, Chroma — in seven lines

The smallest useful Chroma example is shorter than most config files:

```python
import chromadb
from chromadb.utils import embedding_functions

client = chromadb.PersistentClient(path="./chroma_data")

embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection = client.create_collection(
    name="demo_docs",
    embedding_function=embedding_func,
    metadata={"hnsw:space": "cosine"},
)

collection.add(
    documents=[
        "The latest iPhone has an impressive camera.",
        "Bali has beautiful beaches.",
        "Einstein revolutionized physics with relativity.",
        "Italian pizza is famous for its thin crust.",
    ],
    ids=["d1", "d2", "d3", "d4"],
    metadatas=[
        {"genre": "tech"},
        {"genre": "travel"},
        {"genre": "science"},
        {"genre": "food"},
    ],
)

result = collection.query(query_texts=["delicious food"], n_results=1)
print(result["documents"])
# [['Italian pizza is famous for its thin crust.']]
```

Read this carefully because every single line is doing something worth understanding.

`PersistentClient(path=...)` opens (or creates) a Chroma data directory. There's also an in-memory `EphemeralClient` for tests and an `HttpClient` for talking to a running Chroma server or [Chroma Cloud](https://docs.trychroma.com/) — same API, different transport.

`SentenceTransformerEmbeddingFunction` wraps the model from Part 2. The collection holds a reference to it, so when you call `collection.add(documents=[...])` with raw strings, Chroma embeds them for you behind the scenes. You can also pass `embeddings=[...]` directly if you want to embed externally.

`metadata={"hnsw:space": "cosine"}` is the most important magic-string in Chroma's API. It tells the underlying HNSW index to use cosine distance for similarity. **The default is squared L2** ([per the Chroma docs](https://docs.trychroma.com/docs/collections/configure)), which is fine for unit-normalized vectors (it ranks identically to cosine, per the algebra in Part 1) but trips people up because the *distance numbers it returns* look unfamiliar. I always set this explicitly.

`collection.add(...)` takes parallel lists of `documents`, `ids`, and `metadatas`. The metadata is a free-form dict per document — anything JSON-serializable — and Chroma builds secondary indexes over it so you can filter on it at query time.

`collection.query(query_texts=["delicious food"], n_results=1)` embeds the query string with the same model the collection was configured with, then asks the HNSW index for the nearest neighbor. The query came back with the pizza document not because the word "food" appears in it (it doesn't) but because both inputs map to similar regions of the model's geometry. This is the entire point of vector search.

---

## What Chroma is doing under the hood: HNSW in 200 words

When you call `collection.query(...)`, Chroma is not iterating over every embedding and computing a cosine. It's traversing a [**Hierarchical Navigable Small World** graph](https://arxiv.org/abs/1603.09320) — Malkov & Yashunin's 2016 algorithm that's now the default approximate-nearest-neighbor index in basically every vector DB on the market.

The intuition: build a multi-layer graph where the bottom layer contains every vector and connects each one to its closest neighbors, while higher layers contain progressively sparser samples connected by long-range "highway" edges. To find the nearest neighbor of a query vector, you start at the top, greedily walk toward the query, drop down a layer when you can't get closer at the current level, and repeat until you bottom out. The result is roughly **logarithmic query complexity** — sublinear in the corpus size, which is what makes vector search at scale possible.

```mermaid
flowchart TD
    subgraph L2["Layer 2 (sparse highways)"]
        A2((A)) --- B2((B))
        B2 --- C2((C))
    end
    subgraph L1["Layer 1"]
        A1((A)) --- D1((D)) --- E1((E)) --- B1((B))
        B1 --- F1((F)) --- C1((C))
    end
    subgraph L0["Layer 0 (every vector)"]
        A0((A)) --- D0((D)) --- E0((E))
        E0 --- B0((B)) --- F0((F))
        F0 --- G0((G)) --- C0((C))
        D0 --- H0((H))
    end
    Q[Query] -.search starts here.-> A2
    A2 -.descend.-> A1
    A1 -.descend.-> H0
```

Three knobs are exposed to you, all set as collection metadata at creation time ([per Chroma's collection config docs](https://docs.trychroma.com/docs/collections/configure)):

- **`hnsw:M`** — the maximum number of neighbors per node in the graph (default 16; typical range 8–64). Higher M means a denser graph: better recall, more memory, slower indexing.
- **`hnsw:construction_ef`** — the size of the candidate list when *building* the graph (default 100). Higher = better-quality graph, slower index build.
- **`hnsw:search_ef`** — the size of the candidate list when *querying* (default 10). Higher = better recall, slower query.

You almost never want to touch these on day one. The defaults are tuned for general-purpose use. Where they matter is when you're at scale and you can measure that, say, your recall@10 has dropped to 92% and you'd like 98%. Bumping `hnsw:search_ef` from 10 to 100 will get you most of the way there, at the cost of perhaps 2-3x the per-query latency. [Pinecone's HNSW guide](https://www.pinecone.io/learn/series/faiss/hnsw/) is the best free explainer I've found of the recall-vs-latency tradeoff, with concrete numbers.

---

## A real example: car reviews with metadata filtering

The Hello-World example above is misleading because it has four documents and trivial queries. The interesting Chroma muscles get used the moment you have realistic data with structured metadata — at which point a vector DB becomes much more useful than a search index, because you can mix semantic and structured filters in one query.

The Real Python course I'm following uses an Edmunds car-reviews dataset. Each review has a free-text body, a numeric rating, a vehicle year, a make, and a model. We want to be able to answer queries like:

> "Find me five positive reviews discussing performance, only for 2017 vehicles."

That query has a semantic part ("positive" and "performance") and a structured part ("rating ≥ 4 AND year = 2017"). Pure full-text search can't do the first part well. Pure SQL can't do the first part at all. A vector database with metadata filters does both natively.

### Step 1: ETL with Polars

The raw data is a few hundred thousand rows of CSV. We need to clean, filter, and reshape it into the parallel `(ids, documents, metadatas)` lists Chroma expects. [Polars](https://docs.pola.rs/) — a fast columnar dataframe library written in Rust — is overkill for this size, but the lazy API is genuinely pleasant once you've used it once.

```python
# car_data_etl.py
import pathlib
import polars as pl


def prepare_car_reviews_data(
    data_path: pathlib.Path,
    vehicle_years: list[int] = [2017],
) -> dict:
    """Read raw CSVs, derive Vehicle_Year, filter, and reshape for Chroma."""
    schema_overrides = {
        "": pl.Int64,
        "Review_Date": pl.Utf8,
        "Author_Name": pl.Utf8,
        "Vehicle_Title": pl.Utf8,
        "Review_Title": pl.Utf8,
        "Review": pl.Utf8,
        "Rating": pl.Float64,
    }

    car_reviews = pl.scan_csv(data_path, schema_overrides=schema_overrides)

    car_review_db_data = (
        car_reviews.with_columns([
            (pl.col("Vehicle_Title")
                .str.split(by=" ").list.get(0).cast(pl.Int64)).alias("Vehicle_Year"),
            (pl.col("Vehicle_Title")
                .str.split(by=" ").list.get(1)).alias("Vehicle_Model"),
        ])
        .filter(pl.col("Vehicle_Year").is_in(vehicle_years))
        .select(["Review_Title", "Review", "Rating", "Vehicle_Year", "Vehicle_Model"])
        .sort(["Vehicle_Model", "Rating"])
        .collect()
    )

    ids = [f"review{i}" for i in range(car_review_db_data.shape[0])]
    documents = car_review_db_data["Review"].to_list()
    metadatas = car_review_db_data.drop("Review").to_dicts()

    return {"ids": ids, "documents": documents, "metadatas": metadatas}
```

Two patterns worth noting. First, the year and model are *derived* from the `Vehicle_Title` string ("2017 Toyota Camry") and pulled into their own columns specifically because we want to filter on them later — anything you'll filter on must live in metadata, not in the document body. Second, the `metadatas` field is the entire row *minus* the `Review` text, which is what becomes the embedded document. Splitting like this is the convention.

### Step 2: Build the collection

The build step is where we batch-add the documents and let Chroma embed them. This is by far the slowest part of the whole pipeline — embedding ~15K reviews on a CPU takes a few minutes — so we use [`more-itertools.batched`](https://more-itertools.readthedocs.io/en/stable/api.html#more_itertools.batched) to chunk the work and avoid loading every embedding into memory at once. (On Python ≥ 3.12 you can use the stdlib [`itertools.batched`](https://docs.python.org/3/library/itertools.html#itertools.batched) and drop the dependency entirely.)

```python
# chroma_utils.py
import pathlib
import chromadb
from chromadb.utils import embedding_functions
from more_itertools import batched


def build_chroma_collection(
    chroma_path: pathlib.Path,
    collection_name: str,
    embedding_func_name: str,
    ids: list[str],
    documents: list[str],
    metadatas: list[dict],
    distance_func_name: str = "cosine",
) -> None:
    """Create a Chroma collection and add documents in batches."""
    chroma_client = chromadb.PersistentClient(chroma_path)

    embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=embedding_func_name
    )

    collection = chroma_client.create_collection(
        name=collection_name,
        embedding_function=embedding_func,
        metadata={"hnsw:space": distance_func_name},
    )

    for batch in batched(range(len(documents)), 200):
        start, end = batch[0], batch[-1] + 1
        collection.add(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )
```

For this collection I'm using `multi-qa-MiniLM-L6-cos-v1` instead of the generic `all-MiniLM-L6-v2`. That choice was the whole point of the digression in Part 2: the queries are going to be short ("positive reviews about performance") and the documents are going to be paragraph-length reviews. That's an asymmetric retrieval task, and the `multi-qa-*` model is fine-tuned for exactly that shape.

```python
# build_index.py — one-shot script you run once
from car_data_etl import prepare_car_reviews_data
from chroma_utils import build_chroma_collection

DATA_PATH = "data/archive/*"
CHROMA_PATH = "car_review_embeddings"
EMBEDDING_FUNC_NAME = "multi-qa-MiniLM-L6-cos-v1"
COLLECTION_NAME = "car_reviews"

reviews = prepare_car_reviews_data(DATA_PATH)
build_chroma_collection(
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBEDDING_FUNC_NAME,
    reviews["ids"],
    reviews["documents"],
    reviews["metadatas"],
)
```

After this runs, `car_review_embeddings/` on disk contains a SQLite file and a binary HNSW index that together represent the collection. You can `git ignore` it.

### Step 3: Query, with filters

Now the payoff. To re-open the collection from a separate script:

```python
import chromadb
from chromadb.utils import embedding_functions

CHROMA_PATH = "car_review_embeddings"
EMBEDDING_FUNC_NAME = "multi-qa-MiniLM-L6-cos-v1"
COLLECTION_NAME = "car_reviews"

client = chromadb.PersistentClient(CHROMA_PATH)
embedding_func = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=EMBEDDING_FUNC_NAME
)
collection = client.get_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_func,
)

great_reviews = collection.query(
    query_texts=["Find me positive reviews that discuss the car's performance"],
    n_results=5,
    include=["documents", "distances", "metadatas"],
)

print(great_reviews["documents"][0][0])
# 'Great all around car with great balance of performance and comfort.
#  Terrific technology too.'
```

Notice that `get_collection` requires the *same* `embedding_function` we built the collection with. Chroma doesn't (yet) persist the embedding-function identity along with the collection, so you have to remember it yourself — and pass the wrong one and you have the model-drift bug from Part 2 in less than ten lines of code. (More on this in the anti-patterns section.)

To add the structured filter — only 2017 vehicles with a rating ≥ 4 — Chroma exposes a Mongo-style `where` clause:

```python
great_reviews = collection.query(
    query_texts=["positive reviews about performance"],
    n_results=5,
    include=["documents", "metadatas", "distances"],
    where={
        "$and": [
            {"Rating": {"$gte": 4}},
            {"Vehicle_Year": {"$eq": 2017}},
        ]
    },
)
```

The supported operators are `$eq`, `$ne`, `$gt`, `$gte`, `$lt`, `$lte`, `$in`, `$nin`, `$and`, `$or`. There's also `where_document` for filtering on substring matches in the document text. This combination — semantic top-k with hard structured filters — is the part that actually replaces a lot of what people previously stitched together with Elasticsearch.

---

## CRUD operations, briefly

You can also `update`, `delete`, `get`, and `count`:

```python
collection.update(
    ids=["review42"],
    documents=["The new iPhone is awesome!"],
    metadatas=[{"genre": "tech"}],
)

collection.delete(ids=["review42"])

snapshot = collection.get(ids=["review1", "review2"])
print(collection.count())
```

`update` re-embeds the document and replaces the vector. `delete` removes the vector and metadata but doesn't shrink the on-disk file (HNSW graphs don't reclaim space well; periodic full rebuilds are the standard practice if delete volume is high).

---

## Anti-patterns, the ChromaDB edition

Three failure modes I've watched teams hit, in order of how often I see them.

### 1. Forgetting to set `hnsw:space` and then puzzling over distance numbers

The default index is squared L2. If you `add()` documents and then look at `query_results["distances"]`, you'll see numbers in the range 0.5 to 1.5 and assume they're cosine distances (which would be 0–2). They're not. Squared L2 on unit-normalized vectors actually produces values from 0 to 4. The *ranking* is identical to cosine, so your top-k results are correct — you just can't interpret the numbers without converting. Always pass `metadata={"hnsw:space": "cosine"}` at creation time unless you have a reason not to. You can't change it after the fact without rebuilding the collection.

### 2. Recreating the collection with the wrong embedding function

```python
# Build:
collection = client.create_collection(
    name="reviews",
    embedding_function=SentenceTransformerEmbeddingFunction("multi-qa-MiniLM-L6-cos-v1"),
)

# Six months later, in a different file:
collection = client.get_collection(
    name="reviews",
    embedding_function=SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2"),  # ← wrong
)
```

This is the model-drift anti-pattern from Part 2, dressed up in Chroma's API. The query path will silently produce vectors in a different space than the indexed documents. **No exception is raised.** Queries will return *something* (HNSW always returns top-k), but it'll be noise. The defense: define the embedding-function configuration in exactly one place (a `config.py` or environment variable) and import it everywhere, including in tests.

### 3. Not batching `add()` calls

```python
for review in reviews:               # ← one-by-one, the slow path
    collection.add(
        ids=[review.id],
        documents=[review.text],
        metadatas=[review.metadata],
    )
```

Each `add()` call triggers an embedding model invocation and an HNSW insert. Doing this one row at a time is roughly an order of magnitude slower than batching, because the embedding model can vectorize across a batch. Use `more-itertools.batched` (or any batching helper) and pass batches of 100–500 documents per call. The car-reviews script above batches at 200, which is a reasonable default.

---

## What's next

We have a working vector store with thousands of documents indexed, semantic search that returns relevant results, and structured metadata filtering on top. That's already enough to power a "find similar reviews" feature, a duplicate-detection system, or a smart-tag autocompleter.

The thing it isn't yet is the application most people building this in 2026 actually want: a chatbot or assistant that can answer free-form questions over a corpus, with cited sources. That's **RAG** — Retrieval-Augmented Generation — and it's three more pieces on top of what we've already built: the LLM, the prompt that stitches retrieved context into the model's input, and the production hygiene that keeps the whole thing honest.

In **Part 4**, the final post in this series, I'll connect the car-reviews collection to a Gemini model, walk through what changes when you add a generation step, survey how Chroma compares to Pinecone, Weaviate, Qdrant, and pgvector, and close with the production-readiness checklist I wish I'd had on day one.

— anand
