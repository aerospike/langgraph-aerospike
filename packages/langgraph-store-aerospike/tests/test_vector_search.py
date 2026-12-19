import asyncio

import pytest
from aerospike_sdk import DataSet, OperationResult

pytestmark = pytest.mark.usefixtures("vector_supported")


class TestVectorStorage:
    """Test vector embedding storage and retrieval."""

    def test_store_and_retrieve_embedding(self, store, session, namespace):
        """Store item with embedding and retrieve it."""
        # Create item with embedding
        embedding = [0.1, 0.2, 0.3, 0.4]
        value = {
            "text": "hello world",
            "__embedding__": embedding,
        }

        store.put(namespace=("docs",), key="doc1", value=value)

        # Retrieve and verify
        item = store.get(namespace=("docs",), key="doc1")
        assert item is not None
        assert item.value["text"] == "hello world"
        # __embedding__ should be removed from stored value
        assert "__embedding__" not in item.value

        record = session.get(DataSet.of(namespace, store.set).id("docs|doc1"))
        vector = OperationResult(record.bins["embedding"]).get_vector()
        assert list(vector) == pytest.approx(embedding)

    def test_store_multiple_embeddings(self, store):
        """Store multiple items with different embeddings."""
        embeddings = [
            [0.1, 0.2, 0.3],
            [0.9, 0.8, 0.7],
            [0.5, 0.5, 0.5],
        ]

        for i, emb in enumerate(embeddings):
            store.put(
                namespace=("docs",),
                key=f"doc{i}",
                value={"text": f"doc {i}", "__embedding__": emb},
            )

        # Verify all stored
        for i in range(3):
            item = store.get(namespace=("docs",), key=f"doc{i}")
            assert item is not None


class TestVectorSearch:
    """Test vector similarity search (cosine, euclidean, dotproduct)."""

    def test_search_after_replacing_retaining_and_clearing_vector(self, store, session, namespace):
        ns = ("docs",)
        query = [1.0, 0.0]
        store.put(ns, "anchor", {"__embedding__": [0.5, 0.5]})
        store.put(ns, "doc", {"__embedding__": query})
        assert [item.key for item in store.search(ns, query=query)] == ["doc", "anchor"]

        store.put(ns, "doc", {"text": "replaced", "__embedding__": [0.0, 1.0]})
        assert [item.key for item in store.search(ns, query=query)] == ["anchor", "doc"]

        store.put(ns, "doc", {"text": "retained"})
        results = store.search(ns, query=query)
        assert [item.key for item in results] == ["anchor", "doc"]
        assert results[1].score == pytest.approx(0.0)
        assert results[1].value == {"text": "retained"}

        store.put(ns, "doc", {"text": "cleared", "__embedding__": None})
        assert [item.key for item in store.search(ns, query=query)] == ["anchor"]
        record = session.get(DataSet.of(namespace, store.set).id("docs|doc"))
        assert "embedding" not in record.bins
        assert record.bins["value"] == {"text": "cleared"}

    def test_cosine_similarity_search(self, store):
        """Search by cosine similarity and verify Top-K ranking."""
        # Store vectors: [1, 0], [0, 1], [0.7, 0.7] (normalized)
        vectors = [
            ([1.0, 0.0], "doc_right"),
            ([0.0, 1.0], "doc_up"),
            ([0.7071, 0.7071], "doc_diagonal"),  # ~45 degrees
        ]

        for emb, key in vectors:
            store.put(
                namespace=("test",),
                key=key,
                value={"text": key, "__embedding__": emb},
            )

        # Query with [1, 0] — should rank doc_right first
        query_embedding = [1.0, 0.0]
        results = store.search(
            ("test",),
            query=query_embedding,
            limit=10,
        )

        assert len(results) == 3
        assert results[0].key == "doc_right"  # Cosine sim = 1.0
        assert abs(results[0].score - 1.0) < 0.01
        assert results[1].key == "doc_diagonal"  # Cosine sim ≈ 0.707
        assert results[2].key == "doc_up"  # Cosine sim = 0.0

    def test_euclidean_distance_search(self, store):
        """Search by euclidean distance and verify Top-K ranking."""
        # Store points: (0, 0), (1, 1), (3, 0)
        vectors = [
            ([0.0, 0.0], "origin"),
            ([1.0, 1.0], "diagonal"),
            ([3.0, 0.0], "far"),
        ]

        for emb, key in vectors:
            store.put(
                namespace=("search",),
                key=key,
                value={"text": key, "__embedding__": emb},
            )

        # Query from (1, 0) — euclidean squared distance
        # To origin: 1^2 + 0^2 = 1
        # To diagonal: (1-1)^2 + (0-1)^2 = 1
        # To far: (1-3)^2 + 0^2 = 4
        query_embedding = [1.0, 0.0]
        results = store.search(
            ("search",),
            query={
                "embedding": query_embedding,
                "metric": "euclidean",
            },
            limit=10,
        )

        assert len(results) == 3
        assert results[0].key in ("origin", "diagonal")  # Distance 1
        assert results[2].key == "far"  # Distance 4
        assert [r.score for r in results] == pytest.approx([1.0, 1.0, 4.0])

    def test_dotproduct_search(self, store):
        """Search by dot product."""
        vectors = [
            ([1.0, 0.0], "x_axis"),
            ([0.0, 1.0], "y_axis"),
            ([2.0, 2.0], "both"),
        ]

        for emb, key in vectors:
            store.put(
                namespace=("dp",),
                key=key,
                value={"text": key, "__embedding__": emb},
            )

        # Dot product with [2, 1]
        # [1, 0] · [2, 1] = 2
        # [0, 1] · [2, 1] = 1
        # [2, 2] · [2, 1] = 6
        query_embedding = [2.0, 1.0]
        results = store.search(
            ("dp",),
            query={"embedding": query_embedding, "metric": "dotproduct"},
            limit=10,
        )

        assert len(results) == 3
        assert results[0].key == "both"  # Dot product = 6
        assert results[1].key == "x_axis"  # Dot product = 2
        assert results[2].key == "y_axis"  # Dot product = 1
        assert [r.score for r in results] == pytest.approx([6.0, 2.0, 1.0])


class TestVectorSearchFilters:
    """Test vector search combined with scalar filters and namespace prefix."""

    def test_vector_search_with_namespace_filter(self, store):
        """Vector search respects namespace prefix."""
        # The wrong namespace has a better score than the match.
        store.put(
            namespace=("docs", "ai"),
            key="ai1",
            value={"text": "AI paper", "__embedding__": [0.9, 0.1]},
        )
        store.put(
            namespace=("docs", "biology"),
            key="bio1",
            value={"text": "Bio paper", "__embedding__": [1.0, 0.0]},
        )

        # Search only in docs/ai
        results = store.search(
            ("docs", "ai"),
            query=[1.0, 0.0],
            limit=1,
        )

        assert len(results) == 1
        assert results[0].key == "ai1"

    def test_vector_search_with_scalar_filter(self, store):
        """Vector search respects scalar filters."""
        # Store items with status field
        store.put(
            namespace=("items",),
            key="active1",
            value={"status": "active", "text": "a1", "__embedding__": [0.9, 0.1]},
        )
        store.put(
            namespace=("items",),
            key="inactive1",
            value={"status": "inactive", "text": "i1", "__embedding__": [1.0, 0.0]},
        )

        # Search only active items
        results = store.search(
            ("items",),
            query=[1.0, 0.0],
            filter={"status": "active"},
            limit=1,
        )

        assert len(results) == 1
        assert results[0].key == "active1"


class TestVectorSearchPagination:
    """Test offset and limit with vector search."""

    def test_offset_and_limit(self, store):
        """Offset and limit apply after ranking."""
        # Store 5 items
        for i in range(5):
            store.put(
                namespace=("pages",),
                key=f"item{i}",
                value={"text": f"item {i}", "__embedding__": [float(i), 0.0]},
            )

        # All embeddings are collinear, so cosine scores would tie at 1.0.
        # Use euclidean so the ranking is deterministic:
        # distances (4-i)^2 -> item4, item3, item2, item1, item0.
        # Get page 2 (items 2-3)
        results = store.search(
            ("pages",),
            query={"embedding": [4.0, 0.0], "metric": "euclidean"},
            limit=2,
            offset=2,
        )

        assert len(results) == 2
        # Should be items 2 and 1 (after skipping 4 and 3)
        assert [r.key for r in results] == ["item2", "item1"]
        assert store.search(("pages",), query=[1.0, 0.0], offset=1000, limit=2) == []
        assert store.search(("pages",), query=[1.0, 0.0], limit=0) == []


class TestVectorSearchErrors:
    """Test error handling for invalid vector operations."""

    def test_dimension_mismatch(self, store):
        """A dimension mismatch should exclude the record."""
        # Store 3D embedding
        store.put(
            namespace=("dims",),
            key="vec3d",
            value={"text": "3d", "__embedding__": [1.0, 0.0, 0.0]},
        )

        # Query with 2D embedding — should skip the 3d record
        results = store.search(
            ("dims",),
            query=[1.0, 0.0],  # 2D
            limit=10,
        )

        assert len(results) == 0  # No compatible records

    @pytest.mark.parametrize(
        ("metric", "expected"),
        [("euclidean", ["near", "far"]), ("dotproduct", ["far", "near"])],
    )
    def test_incompatible_embeddings_rank_last(self, store, session, namespace, metric, expected):
        store.put(("mixed",), "missing", {"text": "no embedding"})
        store.put(("mixed",), "wrong_dim", {"__embedding__": [1.0]})
        store.put(("mixed",), "near", {"__embedding__": [1.0, 0.0]})
        store.put(("mixed",), "far", {"__embedding__": [3.0, 0.0]})
        store.put(("mixed",), "wrong_type", {"text": "embedding stored as a list"})
        session.upsert(DataSet.of(namespace, store.set).id("mixed|wrong_type")).put(
            {"embedding": [1.0, 0.0]}
        ).execute()

        query = {"embedding": [1.0, 0.0], "metric": metric}
        assert [r.key for r in store.search(("mixed",), query=query, limit=2)] == expected
        assert [r.key for r in store.search(("mixed",), query=query, limit=10, offset=1)] == (
            expected[1:]
        )

    @pytest.mark.parametrize("query", [[], {"embedding": []}, {}, {"embedding": None}])
    def test_empty_vector_query_does_not_fall_back_to_scalar(self, store, query):
        store.put(("mixed",), "scalar", {"text": "no embedding"})
        with pytest.raises(ValueError):
            store.search(("mixed",), query=query)

    def test_invalid_metric(self, store):
        """Invalid metric name should raise ValueError."""
        store.put(
            namespace=("test",),
            key="test",
            value={"text": "test", "__embedding__": [1.0, 0.0]},
        )

        with pytest.raises(ValueError, match="Unsupported.*metric"):
            store.search(
                ("test",),
                query={"embedding": [1.0, 0.0], "metric": "invalid"},
            )


def test_async_vector_search_can_opt_out_of_fractional_ttl_refresh(store, session, namespace):
    store.ttl_config = {"default_ttl": 1.5, "refresh_on_read": True}
    key = DataSet.of(namespace, store.set).id("docs|async")

    async def exercise_store():
        await store.aput(("docs",), "async", {"__embedding__": [1.0]}, ttl=0.5)
        assert 0 < (await asyncio.to_thread(session.get, key)).ttl <= 30

        results = await store.asearch(("docs",), query=[1.0], refresh_ttl=False)
        assert [item.key for item in results] == ["async"]
        assert 0 < (await asyncio.to_thread(session.get, key)).ttl <= 30

        results = await store.asearch(("docs",), query=[1.0])
        assert [item.key for item in results] == ["async"]
        assert results[0].score == pytest.approx(1.0)
        assert 60 < (await asyncio.to_thread(session.get, key)).ttl <= 90

    asyncio.run(exercise_store())
