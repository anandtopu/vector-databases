# Vector Databases, From Scratch — Part 2: From Words to Sentences (and How to Pick a Model)

*Part 2 of a four-part series. [Part 1](part1-embeddings-and-cosine-similarity.md) covered what an embedding is and why cosine similarity is the right way to compare them. This post is about the leap from word-level vectors to sentence- and document-level vectors — which is the leap you actually need to make to build anything useful — and the surprisingly under-discussed question of how to pick an embedding model.*

---

## The problem with word vectors

In Part 1 I used spaCy's word vectors to show that cat and dog land near each other and cat and spaceship don't. That's a nice party trick, but if you sit with it for a minute, you'll notice it doesn't get you to anything practical. The unit of meaning in real applications is almost never a single word. It's a sentence. A paragraph. A help-desk ticket. A product review. A code comment.

So the obvious question is: how do you get from a vector per word to a vector per *thing-that-is-actually-a-document*?

The first idea everyone has — including me, the first time I saw this — is to just **average the word vectors**. Take "the cat sat on the mat", look up each word's 300-dim vector, average them component-wise, and call the result a sentence vector. Easy.

This works less well than you'd hope. Averaging treats every word as equally important, which means filler words drown out content words. It throws away word order entirely, so "dog bites man" and "man bites dog" produce identical vectors. And it has no sense of compositional meaning — "not good" averages to roughly "good" because the negation contributes a small vector that gets washed out.

What we want is a model that has been *trained on the task* of producing one good vector for an arbitrary span of text. That's what sentence-transformers does.

---

## Sentence-Transformers, briefly

[Sentence-Transformers](https://www.sbert.net/) (also called SBERT) is a Python framework, originally from the UKP Lab at TU Darmstadt, that takes a transformer-based language model — typically a BERT or RoBERTa variant — and fine-tunes it on a contrastive objective: given pairs or triplets of sentences labeled as "similar" or "dissimilar," learn to produce vectors such that similar sentences land close together and dissimilar ones land far apart.

The result is a model whose `encode(text)` method returns a single fixed-size vector for any input string, with the property we actually care about: cosine similarity in the output space corresponds reasonably well to semantic similarity in human judgment.

I'm going to skip the architectural details (the original 2019 [SBERT paper by Reimers & Gurevych](https://arxiv.org/abs/1908.10084) is the source if you want them) and jump to using one. The model I'll use throughout this post is `all-MiniLM-L6-v2`, which is the de-facto default sentence-transformers model in the wild — it's small (~80MB), fast on CPU, and produces 384-dimensional vectors. Its [Hugging Face model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) describes it as a 6-layer distilled MiniLM fine-tuned on roughly 1.17 billion sentence pairs drawn from Reddit, S2ORC papers, WikiAnswers, PAQ, Stack Exchange, MS MARCO, and a couple dozen other sources, with a maximum sequence length of 256 word-pieces.

```mermaid
flowchart LR
    A["Input text<br/>(arbitrary length, up to 256 tokens)"] --> B[Tokenizer]
    B --> C[Transformer encoder<br/>6 layers, MiniLM]
    C --> D[Mean pooling<br/>over token outputs]
    D --> E[L2 normalization]
    E --> F["Output vector<br/>(384 floats, length 1)"]
```

The pipeline is: tokenize the input, run it through a 6-layer transformer encoder, mean-pool the per-token output vectors into a single vector, and L2-normalize so the result has length 1. (Remember from Part 1: once vectors are unit-length, cosine similarity becomes a single dot product.)

---

## A four-sentence demo

The example I want to walk through is the smallest possible test of "does this thing actually understand meaning, or is it pattern-matching tokens?" Take four sentences. Two are paraphrases of each other. The other two are paraphrases of each other. Compare the cross-pair similarities.

```python
from sentence_transformers import SentenceTransformer
import numpy as np


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))


model = SentenceTransformer("all-MiniLM-L6-v2")

texts = [
    "The cat stared at me passive-aggressively.",       # T1
    "The feline looked at me with attitude.",            # T2 — paraphrase of T1
    "Her dinner was late, and she knew it.",             # T3
    "She was aware that her supper was late.",           # T4 — paraphrase of T3
]

embeddings = model.encode(texts)
print(embeddings.shape)
# (4, 384)

emb = dict(zip(texts, embeddings))

print(f"T1 ↔ T2 (paraphrase):     {cosine(emb[texts[0]], emb[texts[1]]):.3f}")
print(f"T3 ↔ T4 (paraphrase):     {cosine(emb[texts[2]], emb[texts[3]]):.3f}")
print(f"T1 ↔ T4 (unrelated):      {cosine(emb[texts[0]], emb[texts[3]]):.3f}")
```

Output (your numbers may differ by a few thousandths if Hugging Face has republished the model since I ran this):

```
T1 ↔ T2 (paraphrase):     0.637
T3 ↔ T4 (paraphrase):     0.853
T1 ↔ T4 (unrelated):      0.159
```

A few things worth noticing:

**The model handles "feline" ≡ "cat" without seeing the word "cat" at all in the second sentence.** Bag-of-words couldn't do that. TF-IDF couldn't do that. The model knows these tokens occupy nearby regions of meaning-space because it saw them used interchangeably across billions of training sentences.

**The two paraphrase scores aren't equal.** T3 ↔ T4 (0.853) is much tighter than T1 ↔ T2 (0.637), even though both pairs are roughly equivalent rephrasings. This is your first concrete encounter with the anti-pattern from Part 1: **absolute cosine scores are not interpretable on their own**. 0.637 doesn't mean "63% similar." It means "more similar than 0.4-ish, less similar than 0.85-ish, in this model's geometry, on this data." If you tried to set a global threshold of 0.7 across all of your queries, you'd correctly catch T3↔T4 and incorrectly reject T1↔T2 — even though both should be matches.

**The unrelated pair scores 0.159, not 0.** Pure noise pairs in normalized embedding space tend to score around 0.0–0.2, not exactly zero. This is partly because the embedding space isn't perfectly isotropic (a known issue with BERT-family embeddings — see the *anisotropy* literature) and partly because most English sentences share *some* low-level structural features that pull their embeddings off perpendicular.

---

## Picking an embedding model

This is the part of the embeddings world that nobody seems to talk about until you're already in production with the wrong model. Here's the framework I've settled on after watching enough teams (including my own) make this choice badly.

### The dimensions you actually care about

```mermaid
flowchart TD
    A[Choosing an embedding model] --> B[Domain match]
    A --> C[Output dimension]
    A --> D[Inference latency]
    A --> E[Hosting model]
    A --> F[Multilingual?]

    B --> B1["Generic text → all-mpnet-base-v2,<br/>all-MiniLM-L6-v2"]
    B --> B2["Q&A / asymmetric search →<br/>multi-qa-MiniLM-L6-cos-v1"]
    B --> B3["Code → CodeBERT, voyage-code-2"]
    B --> B4["Domain-specific → fine-tune your own"]

    C --> C1["384 dim — small index, fast"]
    C --> C2["768 dim — quality bump, ~2x storage"]
    C --> C3["1536+ dim — diminishing returns"]

    E --> E1["Local / self-host:<br/>sentence-transformers"]
    E --> E2["Hosted API:<br/>OpenAI, Cohere, Voyage"]
```

**Domain match comes first.** If your corpus is English product reviews, a generic model trained on web text is fine. If your corpus is medical literature, a model fine-tuned on PubMed will eat a generic model's lunch. If your queries are short questions and your documents are long answers (an *asymmetric* retrieval task — the typical RAG shape), use a model trained for that, like [`multi-qa-MiniLM-L6-cos-v1`](https://huggingface.co/sentence-transformers/multi-qa-MiniLM-L6-cos-v1) instead of the symmetric `all-MiniLM-L6-v2`. The asymmetric model is the same 384-dim base but fine-tuned on roughly 215 million (question, answer) pairs from MS MARCO, Natural Questions, SQuAD 2.0, Stack Exchange and others — exactly the shape of "user query → review chunks" search. The car-reviews lesson I'll dig into in Part 3 uses it for that reason.

**Dimension is mostly a storage and latency knob.** The within-family vs. across-family distinction is what trips people up. *Within* a model family — say, OpenAI's `text-embedding-3-small` (1536 dim) versus `-large` (3072 dim) — more dimensions generally do help. *Across* families, dimension tells you almost nothing: a well-trained 384-dim model will outperform a poorly-trained 1536-dim model, and the MTEB leaderboard is full of examples in both directions. And dimensions are *expensive* — every dimension multiplies your storage, your network bytes per query, and your similarity computation cost. For a million documents, going from 384 to 1536 dimensions roughly quadruples your index size.

**Latency matters more than people expect.** If you're running embeddings on the request path (e.g., embedding a user's query before looking it up), the model has to be fast enough that it doesn't dominate your tail latency. `all-MiniLM-L6-v2` encodes a sentence in ~5–15ms on a modern CPU. Larger models like `all-mpnet-base-v2` are 2–3x slower for a quality bump that's often invisible on real workloads. Benchmark on your hardware before committing.

**Hosting is a real decision.** Self-hosting a sentence-transformer means you eat the cold-start cost (the model has to load into memory once, ~80MB–500MB depending on model) and the inference cost (CPU or GPU time per encoding). A hosted API like OpenAI's `text-embedding-3-small` or Voyage AI's models means you write `client.embeddings.create(...)` and pay per token. Hosted is faster to ship; self-hosted is cheaper at volume and works offline. The right answer depends on your scale and your tolerance for vendor coupling.

The [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard) on Hugging Face is the closest thing to an objective benchmark, but treat it the way you'd treat any benchmark: a useful starting point that absolutely does not relieve you of evaluating on your own data.

### Don't guess — evaluate

The single most useful thing I do when picking a model is to build a small (~50–200 example) labeled evaluation set from my actual corpus, with hand-chosen "this query should retrieve this document" pairs, and measure each candidate model's recall@k on that set. It takes an afternoon, and it has, on multiple occasions, told me to use the model I would have picked second.

---

## The single biggest anti-pattern: model drift

Here is the failure mode I've watched teams hit more times than I'd like to count.

You ship a vector search system. It uses model `M1` to embed both your indexed documents and incoming queries. Everything is good for six months.

Then someone — maybe you, maybe a contractor, maybe a Renovate bot — upgrades the embedding library, or swaps to a "better" model `M2`. The query path now embeds with `M2`. The index is still vectors from `M1`. **The two vector spaces are unrelated coordinate systems.** Cosine similarity between an `M1` document vector and an `M2` query vector is mathematically defined but semantically meaningless — it's like measuring distances on two maps drawn at different scales and orientations and adding the numbers.

Symptoms:

- Recall craters silently. The system still returns *some* results (top-k always returns *something*), but they're noise.
- No error fires. Your logs are clean. Your monitoring dashboard shows "queries per second: nominal."
- Users start filing tickets two days later.

```mermaid
flowchart LR
    subgraph Before["Before swap (consistent)"]
        Q1[Query] --> M1A[Model M1] --> V1[Vector in space A]
        D1[Documents] --> M1B[Model M1] --> V2[Vectors in space A]
        V1 -.cosine.-> V2
    end
    subgraph After["After model swap (broken)"]
        Q2[Query] --> M2A[Model M2] --> V3["Vector in space B ❌"]
        D2[Documents] --> M1C["Model M1 (still)"] --> V4[Vectors in space A]
        V3 -.meaningless.-> V4
    end
```

The fix is conceptually simple and operationally painful: **whenever you change the embedding model, you must re-embed every document in your index.** For a million-document corpus on a managed embedding API, this is a real bill. For a self-hosted setup, it's hours of GPU time. Either way, plan for it.

Three concrete defenses:

1. **Pin the model name in code, including the version tag.** Don't write `SentenceTransformer("all-MiniLM-L6-v2")` and assume Hugging Face won't update the model under you. (They generally don't, but they can.) Pin a specific revision hash if your stakes are high.
2. **Store the model identifier as metadata on every collection.** When you add documents to a Chroma collection, record which model produced the vectors. At query time, assert the embedding function matches before issuing the query.
3. **Have a re-embedding script ready before you launch.** Treat it like a database migration. If you don't have a documented, tested process for re-embedding from scratch, you don't have a vector search system — you have a one-shot demo.

---

## Bonus anti-pattern: chunking, the silent killer

Embedding models have a maximum input length (typically 256 or 512 tokens for sentence-transformers, 8192 for newer models like OpenAI's `text-embedding-3-large`). For documents longer than that limit, you have to **chunk** them first — split the document into smaller pieces, embed each piece, and store the pieces with a pointer back to the parent document.

Naive chunking is "split every 500 characters." This is wrong in interesting ways: it chops sentences mid-word, it puts the start of one logical paragraph at the end of one chunk and the end of that paragraph at the start of the next, and it produces chunks where the most relevant sentence sits awkwardly across the boundary.

Better strategies, in roughly increasing order of effort:

- Split on sentence boundaries (use spaCy or NLTK), then group sentences up to the token limit.
- Use a **sliding window with overlap** — say, 400 tokens per chunk with 50 tokens of overlap between consecutive chunks. This makes sure no concept is severed cleanly at a boundary.
- Use a structure-aware splitter that respects markdown headings, code blocks, or list items. LangChain and LlamaIndex both ship implementations.
- For long-form documents with hierarchy (papers, contracts), produce embeddings at multiple granularities — section, paragraph, sentence — and let the retriever choose the level that best matches the query.

I've seen retrieval quality move dramatically (10–30 percentage points on recall@5) just from fixing chunking, with no model change. It's the single highest-leverage tuning knob in a RAG system, and it's almost always under-invested in.

---

## What's next

We now have a way to turn arbitrary text into a 384-dim unit vector that respects meaning. We have a similarity primitive (cosine). We have a sense of what makes one model better than another for a given task, and we know the two failure modes (model drift, bad chunking) most likely to bite us.

What we don't have is a database. Doing this with a Python `dict` and `numpy.dot` works for ten documents and falls over at ten thousand — both because the linear scan gets slow and because we need persistence, concurrency, metadata filtering, and a query API.

In **Part 3**, we get to ChromaDB: how it organizes collections, how it stores vectors on disk, how its HNSW index makes top-k search sublinear, and how to use metadata filters to combine semantic search with the structured filtering you actually need in production. We'll work through the car-reviews dataset that the Real Python course uses, end to end.

— anand
