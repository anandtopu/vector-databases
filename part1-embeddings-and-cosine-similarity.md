# Vector Databases, From Scratch — Part 1: Why Vectors, and What "Similar" Actually Means

*This is the first post in a four-part series I'm writing as I work through Real Python's "Vector Databases and Embeddings With ChromaDB" course. I want to slow down and explain the parts that the course glides past — particularly the math, because I think the rest of the series only makes sense if you have an honest mental model of what an embedding is and what we're measuring when we ask whether two of them are "similar."*

---

## The problem we're trying to solve

Almost every search system I'd built before this year was a string-matching system in a trench coat. SQL `LIKE`, Postgres full-text search, Elasticsearch they all reduce, eventually, to "does this token appear in that document?" with various amounts of stemming, synonyms, and ranking sprinkled on top.

That works fine until someone types `"my battery dies fast"` into a help-desk search box, and the article they need is titled `"Reduced charge cycles on iPhone 14"`. Zero token overlap. Zero hits. The system is technically correct and operationally useless.

Vector databases exist because, sometime around 2013, the NLP community got good enough at turning text into numbers that "what does this *mean*" started to be a tractable computer science question rather than a philosophy seminar. The numbers in question are called **embeddings**. The databases that index them efficiently are what this series is about.

But before I touch a database, I want to make sure I can answer two questions in plain English:

1. What is an embedding?
2. When we say two embeddings are "similar," what is the actual arithmetic?

If you can answer those, the rest of the stack is mostly engineering.

---

## What is an embedding?

An embedding is a fixed-length list of floating-point numbers that represents some piece of data example a word, a sentence, an image, a user  such that *semantically related inputs land near each other in that number-space*.

That sentence is doing a lot of work, so let me unpack it with the smallest possible example. spaCy ships with a model called `en_core_web_lg` that maps every English word in its vocabulary to a 300-dimensional vector. I can pull a couple out and look at the first ten dimensions of "cat":

```python
>>> import spacy
>>> nlp = spacy.load("en_core_web_lg")
>>> cat = nlp.vocab["cat"].vector
>>> cat.shape
(300,)
>>> cat[:10]
array([-0.15067 , -0.024468, -0.23368 , -0.23378 , -0.18382 ,
        0.32711 , -0.22084 , -0.28777 ,  0.12759 ,  1.1656  ],
      dtype=float32)
```

300 numbers. None of them mean anything I can name. There is no dimension labeled "is-an-animal" or "has-fur." The dimensions are emergent  they fall out of however the model was trained, and humans can't usefully introspect them. What we *can* do is compare two of these vectors and ask the model, in effect, "do you think these two words are about similar things?"

Here's the punchline. Pull out a few more:

```python
>>> dog       = nlp.vocab["dog"].vector
>>> apple     = nlp.vocab["apple"].vector
>>> spaceship = nlp.vocab["spaceship"].vector
```

The vectors for `cat` and `dog` are close together in 300-dimensional space. `cat` and `spaceship` are far apart. We're going to make that statement precise in a minute, but first I want to defend why this is a useful idea at all.

### Why this is more than a parlor trick

The historical arc here is worth a paragraph. In 2013, Mikolov et al. published the [**word2vec** paper](https://arxiv.org/abs/1301.3781), which showed that you could train shallow neural networks on the trivially-easy task of "predict a word from its neighbors in a sentence" and the *side effect* was vectors with linear-algebraic structure that mirrored semantic structure. The famous example: `king - man + woman ≈ queen`, as actual vector arithmetic. That result wasn't an engineered feature; it just fell out. The Stanford [GloVe paper](https://nlp.stanford.edu/pubs/glove.pdf) followed in 2014 with a different training objective (a weighted least-squares fit on the *global* word-word co-occurrence matrix) and similar properties. Those two papers more or less created the field that vector databases serve.

The word vectors I'm pulling out of spaCy above are essentially in this lineage. Modern sentence and document embedding models which I'll cover in Part 2 are descendants, just at higher granularity and trained on different objectives.

### A question worth answering up front: can I look inside the dimensions?

This is the question every backend developer asks the first time they see one of these vectors, and the honest answer is *no, you can't, and that's fine*. There is no dimension labeled `is_animal` or `politeness_level`. The 300 numbers in `cat[:10]` above don't individually mean anything you can name. They are emergent coordinates in a space the model invented while it was training. If you tried to interpret dimension 47 in isolation you'd find it correlates weakly with hundreds of unrelated things and strongly with nothing in particular.

Two practical consequences fall out of that:

- **You can't debug embeddings the way you'd debug a feature vector you designed.** If a similarity score looks wrong, you can't print "the model thinks this document scored low on dimension 113 because…". The model doesn't think in those terms. The only debuggable unit is the *similarity comparison*, not the components.
- **Don't engineer features by hand.** A common impulse is "I'll concatenate the embedding with my own hand-crafted boolean features (`has_url`, `is_question`, `length`)." Don't. The embedding's geometry is calibrated against itself; jamming raw 0/1 features into the same vector pollutes the distance metric. Keep structured features in metadata (we'll come back to this in Part 3) and use them as filters, not as additional dimensions.

This is also the reason that, even today, embedding-based retrieval is most often paired with a **reranker** for high-stakes applications a second-stage model that re-scores the top-k candidates using a richer comparison. We'll get to rerankers in Part 4.

### What embeddings still don't capture well

For all that they're impressive, embeddings are not a solved problem. A few categories where they reliably fall down, and where you should be skeptical of any cosine score:

- **Negation.** "I love this car" and "I do not love this car" often score as more similar than you'd expect the negating word is a small contribution to the averaged vector.
- **Numerical reasoning.** Embeddings encode that a number is *a number*, but two passages comparing "5%" and "50%" can land closer in vector space than a human would tolerate.
- **Specific named entities.** Generic embedding models can confuse different proper nouns that share token patterns (`Apple` the company vs. `apple` the fruit). Domain-tuned models help here.

None of this disqualifies the technique. It does mean that "vector search" is a recall mechanism it gets you a small set of plausibly-relevant candidates and not a substitute for the application-layer logic that decides what to do with them.

---

## "Similar" is an angle, not a distance

Here is the thing I most wish someone had told me on day one: when we ask whether two embeddings are similar, we are *almost always* asking about the **angle between them**, not the distance.

Picture three arrows starting at the origin in 2D space  `v₁ = (2, 2)`, `v₂ = (-2, 2)`, `v₃ = (0, 2)`:

```
            y
            │
       v₂   │   v₃    v₁
        ╲   │   ↑   ╱
         ╲  │   │  ╱
          ╲ │   │ ╱
           ╲│   │╱
   ─────────●─────────  x
            origin
```

`v₁` and `v₂` have the same length but point in different directions (90° apart). `v₁` and `v₃` point in similar directions (45° apart) but have different lengths. If I'm trying to decide whether two pieces of text are *about* similar things, length doesn't matter — direction does. A long document and a short paragraph on the same topic should be measured as similar, even though the long document might (depending on the embedding model) produce a vector with a larger magnitude.

The arithmetic that gives us "angle, ignoring length" is **cosine similarity**:

$$
\text{cosine}(a, b) = \frac{a \cdot b}{\|a\| \cdot \|b\|}
$$

In words: take the dot product of the two vectors, then divide by the product of their lengths. The result is a number between -1 and 1:

- `1` means the vectors point in exactly the same direction.
- `0` means they're perpendicular (totally unrelated).
- `-1` means they point in opposite directions.

For text embeddings, scores are almost always positive, and the interesting range is roughly 0.2 to 1.0.

### Doing it by hand once

I think it's worth doing this by hand once, because every vector database is doing this exact arithmetic millions of times per second under the hood. NumPy makes it almost embarrassingly short:

```python
>>> import numpy as np
>>> v1 = np.array([2, 2])
>>> v2 = np.array([-2, 2])
>>> v3 = np.array([0, 2])
>>>
>>> # The length (Euclidean norm) of v1
>>> np.linalg.norm(v1)
np.float64(2.8284271247461903)
>>>
>>> # The dot product of two perpendicular vectors is zero
>>> v1 @ v2
np.int64(0)
>>>
>>> # Cosine similarity between v1 and v3 — the angle is 45°,
>>> # so we expect cos(45°) ≈ 0.707
>>> (v1 @ v3) / (np.linalg.norm(v1) * np.linalg.norm(v3))
np.float64(0.7071067811865475)
```

The `@` operator is NumPy's matmul/dot-product operator. `np.linalg.norm(v)` computes `sqrt(sum(v**2))`, which is the Euclidean length. Wrap it in a function and you have, basically, the entire similarity primitive that powers the rest of this series:

```python
import numpy as np


def compute_cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors. Range: [-1, 1]."""
    return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
```

Now I can quantify the cat/dog/spaceship intuition I waved at earlier:

```python
>>> compute_cosine_similarity(cat, dog)
np.float32(0.80168545)
>>> compute_cosine_similarity(cat, spaceship)
np.float32(0.13344093)
>>> compute_cosine_similarity(cat, apple)
np.float32(0.2821384)
```

Cat and dog: 0.80. Cat and spaceship: 0.13. Cat and apple: 0.28 (apple is *somewhat* an everyday-noun, so it isn't quite as far away as spaceship). The model has, without anyone telling it, encoded the fact that cats and dogs belong to a tighter conceptual neighborhood than cats and rocket ships.

---

## Why not just use Euclidean distance?

This is the question every developer asks at this point, and it deserves a real answer.

Euclidean distance the straight-line distance between two points also gives you a notion of "closeness." For two unit-length vectors it's even monotonically related to cosine similarity, so they'll sort results identically. So why does basically the entire embeddings world standardize on cosine?

Two reasons:

**1. Magnitude is often noise.** For text embeddings, the *length* of the vector frequently encodes things you don't want to rank by for example, the number of tokens in the input or the model's confidence in the embedding. Cosine similarity throws that away by construction. Euclidean distance keeps it.

**2. Most modern embedding models are L2-normalized at output.** That is, the model itself ensures that every output vector has length 1. (You'll see this called "normalized embeddings" in model cards.) Once vectors are unit-length, **cosine similarity equals the dot product**  the denominator in the formula collapses to 1. That makes the math cheaper at query time, and it's why you'll see vector databases offer `cosine`, `dot`, and `l2` as distance options that are effectively interchangeable on normalized inputs. Pinecone has [a clear walk-through](https://www.pinecone.io/learn/vector-similarity/) of the relationship between the three; the algebraic identity worth memorizing is `||a − b||² = 2 − 2·(a · b)` for unit vectors, which is what makes the rankings agree.

```mermaid
flowchart TD
    A[Two embeddings] --> B{Are they<br/>L2-normalized?}
    B -->|Yes| C[cosine ≡ dot product<br/>≡ monotone in L2]
    B -->|No| D{What encodes the magnitude?}
    D -->|Topic/meaning only| E[Use cosine<br/>length is noise]
    D -->|Confidence or weight| F[Consider dot product<br/>length is signal]
```

The honest summary: **default to cosine** for text embeddings unless you have a specific reason not to. Every example in this series will use it.

### A concrete anti-pattern: treating cosine score as confidence

While we're here, the first anti-pattern of the series, which I'll repeat in Part 4. Cosine similarity is **not** a probability and **not** a confidence score. A score of 0.85 between a query and a document doesn't mean "85% likely to be relevant." It means "the angle is roughly 32 degrees in the model's particular geometry." Two different embedding models will give you wildly different absolute numbers for the same pair of inputs. The only thing the absolute number is reliably good for is *ranking* candidates against the same query, in the same model. If you ever find yourself writing `if score > 0.7: return result`, you are making an empirical claim about your specific model on your specific data  calibrate on a labeled set first, or don't threshold at all and just take top-k.

---

## Putting it together: a one-screen example

Here's the smallest end-to-end story that ties everything in this post together. We have a tiny "knowledge base" of three concepts, each represented as a hand-written 3D vector. A query comes in. We rank.

```python
import numpy as np


def compute_cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))


def find_most_similar(
    query: np.ndarray,
    candidates: dict[str, np.ndarray],
) -> tuple[str, float]:
    """Return the (label, score) pair with highest cosine similarity to query."""
    scored = [
        (label, compute_cosine_similarity(query, vec))
        for label, vec in candidates.items()
    ]
    return max(scored, key=lambda pair: pair[1])


query = np.array([0.9, 0.1, 0.0])
candidates = {
    "cats":    np.array([0.85, 0.15, 0.05]),
    "finance": np.array([0.10, 0.20, 0.90]),
    "weather": np.array([0.40, 0.55, 0.05]),
}

label, score = find_most_similar(query, candidates)
print(f"Best match: {label} (cosine={score:.3f})")
# Best match: cats (cosine=0.997)
```

Read this code carefully. It is, in every way that matters, what a vector database does. The differences between this snippet and ChromaDB are:

- The candidates are loaded from disk (or memory) in a structured collection, not a Python dict.
- The vectors come from a real embedding model that converts text to 384- or 768-dimensional vectors, not from your fingertips.
- The "find max" step uses an approximate-nearest-neighbor index (HNSW, which I'll cover in Part 3) instead of a linear scan, so it stays fast at millions of vectors.
- You can attach metadata to each vector and filter by it (`where Vehicle_Year = 2017`).
- You get persistence, concurrent writes, and a query API.

That's it. That's the whole story. A vector database is a very efficient `find_most_similar` function with a metadata side-table.

---

## What's coming in the rest of the series

In **Part 2**, I'll move from word vectors to *sentence* and *document* vectors using sentence-transformers — which is what you actually use in production — and walk through how to pick an embedding model without just grabbing the first one on Hugging Face's leaderboard.

In **Part 3**, I'll get hands-on with ChromaDB itself: collections, embedding functions, metadata filtering, persistence, and the HNSW index that makes any of this fast at scale.

In **Part 4**, I'll connect the whole thing to an LLM (the canonical "RAG" pattern), survey how Chroma compares to Pinecone, Weaviate, Qdrant, and pgvector, and walk through the production failure modes I've personally watched teams stumble into.

If you want to follow along, the code lives in [my vector-databases repo](https://github.com/anandtopu/vector-databases) — the `code/repl/` folder has the saved REPL transcripts, and each blog post will reference snippets from there.


