# Vector Similarity Search in AerospikeStore

This guide explains how to use vector embeddings with `langgraph-store-aerospike` for semantic search.

## Prerequisites

1. **Aerospike Server 8.2.1+ on every node**, with `VECTOR` bins and Top-K queries
   enabled. For local development, start the released Enterprise Edition image:
   ```bash
   docker run -d --name aerospike -p 3000:3000 --ulimit nofile=15000:15000 \
     -e STORAGE_GB=1 aerospike/aerospike-server-enterprise:8.2.1.0
   ```

2. **Python 3.11+** and `langgraph-store-aerospike` from this workspace (run
   `uv sync --locked` from the repository root), or a published version that
   includes the SDK migration described here. The store installs the released
   `aerospike-sdk==1.1.0` as a dependency.

## Basic Usage

### Store Embeddings

Embeddings are stored via the special `__embedding__` key in the value dict:

```python
from aerospike_sdk import Behavior
from aerospike_sdk.sync import ClusterDefinition
from langgraph.store.aerospike import AerospikeStore

cluster = ClusterDefinition("127.0.0.1", 3000).connect()
if not (cluster.supports_vector() and cluster.supports_query_top_k()):
    raise RuntimeError("Vector search requires VECTOR and Top-K support on every node")
session = cluster.create_session(Behavior.DEFAULT)
store = AerospikeStore(session=session, namespace="test", set="store")

# Create embedding (e.g., from a model)
embedding = [0.1, 0.2, 0.3, 0.4]

# Store with embedding
store.put(
    namespace=("docs", "ai"),
    key="paper_001",
    value={
        "title": "Vectors in Aerospike",
        "author": "Jane Doe",
        "__embedding__": embedding,
    },
)

# The __embedding__ key is removed from stored value (not duplicated)
item = store.get(namespace=("docs", "ai"), key="paper_001")
print(item.value)  # {"title": "...", "author": "..."}
```

`vector_session` is still accepted for compatibility but is unused. The `session`
argument handles both scalar and vector operations.

On upsert, passing a vector replaces the existing embedding. Omitting
`__embedding__` keeps any existing embedding. Pass `"__embedding__": None`
to remove the embedding in the same write that updates the item's value.
The item remains available to scalar reads and searches, but no longer appears
in vector search.

### Search by Similarity

Compute embeddings outside the store: it does not embed item text or accept
raw text as a vector query. Although LangGraph types `query` as `str | None`,
this adapter accepts a list of floats or an `{"embedding": [...], "metric": "..."}`
dict at runtime. Omit `query` for a scalar search.

```python
# Simple cosine similarity search (default)
query_embedding = [0.1, 0.2, 0.3, 0.4]
results = store.search(
    ("docs", "ai"),
    query=query_embedding,
    limit=5,
)

# Results are ranked by distance (highest score first for cosine)
for item in results:
    print(f"{item.key}: similarity={item.score:.4f}")
```

## Distance Metrics

Three metrics are supported:

| Metric | Use Case | Range | Sort Order |
|---|---|---|---|
| **cosine** (default) | General embeddings, semantic search | [-1, 1] | Descending (higher = more similar) |
| **euclidean** | Squared geometric distance, magnitude matters | [0, ∞) | Ascending (lower = more similar) |
| **dotproduct** | Pre-normalized vectors, efficiency | Varies | Descending |

```python
# Squared Euclidean distance
results = store.search(
    ("docs",),
    query={"embedding": query_embedding, "metric": "euclidean"},
    limit=5,
)

# Dot product
results = store.search(
    ("docs",),
    query={"embedding": query_embedding, "metric": "dotproduct"},
    limit=5,
)
```

## Advanced Usage

### Combine with Scalar Filters

Vector search works with namespace prefixes and scalar filters:

```python
# Find similar documents that are marked as "published"
results = store.search(
    ("docs", "published"),
    query=query_embedding,
    filter={"status": "approved"},  # Also filter by scalar field
    limit=10,
)
```

### Pagination

Offset and limit are applied after ranking. Aerospike returns up to
`offset + limit` ranked candidates, capped at 1,000, so only the first
1,000 results are pageable:

```python
# Skip the first 10 matches and return the next 10.
results = store.search(
    ("docs",),
    query=query_embedding,
    limit=10,
    offset=10,
)
```

### Async Support

Async search is inherited from `BaseStore`:

```python
# Async search
results = await store.asearch(
    ("docs",),
    query=query_embedding,
    limit=5,
)
```

## Performance Considerations

### Brute-Force Top-K

Every node evaluates and ranks its matches using `order_by(...).top_k(...)`,
and the SDK merges the ranked results from the nodes. This is exact Top-K,
not ANN/HNSW, and there is no unranked fallback for older nodes. Query cost
depends on the number of matches and embedding dimensions even when `limit` is small.

### Optimization Tips

1. **Use namespace prefixes** to reduce search scope
2. **Combine with scalar filters** to further narrow results
3. **Batch inserts** when storing many embeddings
4. **Monitor query time** with large datasets (watch Aerospike metrics)

## Error Handling

### Dimension Mismatch

Query and stored embeddings must have the same dimension and element type.
The store uses `FLOAT32` vectors:

```python
store.put(namespace=("docs",), key="doc1", value={"__embedding__": [1.0, 2.0]})

# Query with different dimension — record will be skipped
results = store.search(
    ("docs",),
    query=[1.0, 2.0, 3.0],  # 3D vs 2D stored
    limit=5,
)
# results will not include doc1
```

### Missing Embedding

Records without a compatible native `VECTOR` in the `embedding` bin rank
last and are omitted from the returned page:

```python
store.put(namespace=("docs",), key="no_embed", value={"text": "no embedding"})
store.put(namespace=("docs",), key="with_embed", value={"text": "has one", "__embedding__": [1.0]})

results = store.search(
    ("docs",),
    query=[1.0],
    limit=10,
)
# Only with_embed is returned
```

### Invalid Metric

```python
# Raises ValueError
store.search(("docs",), query={"embedding": [1.0], "metric": "invalid"})
```

Empty query embeddings are rejected. Omit `query` for a scalar search.

## Troubleshooting

### Server does not support vector ranking

Check `cluster.supports_vector()` and `cluster.supports_query_top_k()` on
the connected cluster. Both must return `True`; every node must run
Aerospike Server 8.2.1 or later.

### No results from vector search

1. Check that items were stored with `__embedding__` key
2. Verify query embedding has same dimension as stored embeddings
3. Try scalar search to ensure basic store works
4. Check Aerospike logs for errors

## Examples

### RAG Retrieval

```python
# Embed documents at index time
documents = load_documents()
for doc in documents:
    embedding = embed_model.embed(doc["text"])
    store.put(
        namespace=("rag", "documents"),
        key=doc["id"],
        value={
            "source": doc["source"],
            "text": doc["text"],
            "__embedding__": embedding,
        },
    )

# At query time, find similar documents
query_text = "How does Aerospike handle vectors?"
query_embedding = embed_model.embed(query_text)
results = store.search(
    ("rag", "documents"),
    query=query_embedding,
    limit=5,
)

for item in results:
    print(f"Match: {item.value['source']} (score: {item.score:.4f})")
    print(f"Text: {item.value['text'][:100]}...")
```

### Semantic Caching

```python
# Store query-response pairs with embeddings
query_embedding = embed_model.embed(user_query)

# Check cache for similar queries
cached = store.search(
    ("cache", "queries"),
    query=query_embedding,
    limit=1,
)

if cached and cached[0].score > 0.95:  # High similarity threshold
    # Use cached response
    response = cached[0].value["response"]
else:
    # Generate new response
    response = generate_response(user_query)

    # Cache it
    store.put(
        namespace=("cache", "queries"),
        key=generate_id(),
        value={
            "query": user_query,
            "response": response,
            "__embedding__": query_embedding,
        },
    )
```

## References

- [Aerospike Vector Documentation](https://docs.aerospike.com/server/guide/data-types/vectors)
- [LangGraph Store API](https://reference.langchain.com/python/langgraph/store/)
- [Aerospike Python SDK: Vectors and Top-K](https://github.com/aerospike/aerospike-client-python-sdk/blob/v1.1.0/docs/guide/vectors.md)
