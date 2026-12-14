import contextlib
import os

import pytest
from aerospike_sdk import Behavior, DataSet
from aerospike_sdk.exceptions import AerospikeError
from aerospike_sdk.sync import ClusterDefinition

# Single shared set name. Tests that need isolation get it from the
# `truncate_sets` fixture clearing this set before/after every test.
_STORE_SET = "store_test"


@pytest.fixture(scope="session")
def cluster():
    """Connect once for both store tests and server capability checks."""
    host = os.getenv("AEROSPIKE_HOST", "127.0.0.1")
    port = int(os.getenv("AEROSPIKE_PORT", "3000"))
    try:
        connected = ClusterDefinition(host, port).connect()
    except AerospikeError as e:
        message = f"Could not connect to Aerospike at {host}:{port}: {e}"
        if os.getenv("AEROSPIKE_REQUIRE_VECTORS") == "1":
            pytest.fail(message)
        pytest.skip(message)
    with connected:
        yield connected


@pytest.fixture(scope="session")
def session(cluster):
    return cluster.create_session(Behavior.DEFAULT)


@pytest.fixture(scope="session")
def vector_supported(cluster):
    if cluster.supports_vector() and cluster.supports_query_top_k():
        return
    message = "Vector search requires VECTOR and Top-K support on every Aerospike node (8.2.1+)"
    if os.getenv("AEROSPIKE_REQUIRE_VECTORS") == "1":
        pytest.fail(message)
    pytest.skip(message)


@pytest.fixture(scope="session")
def namespace():
    """Aerospike namespace used for tests (matches Docker default)."""
    return os.getenv("AEROSPIKE_NAMESPACE", "test")


@pytest.fixture()
def truncate_sets(session, namespace):
    """Return a callable that truncates the given Aerospike sets.

    Truncate is the idiomatic Aerospike way to wipe state: a single
    server-side op per set, LUT-filtered so any record written *after* the
    call is preserved. Cheap to call before/after every test.
    """

    def _do(sets):
        for s in sets:
            ds = DataSet.of(namespace, s)
            with contextlib.suppress(AerospikeError):
                session.truncate(ds, before_nanos=0)

    return _do


@pytest.fixture()
def store(session, namespace, truncate_sets):
    """Yield a freshly-truncated `AerospikeStore` for each test."""
    from langgraph.store.aerospike.store import AerospikeStore

    truncate_sets((_STORE_SET,))
    try:
        yield AerospikeStore(session=session, namespace=namespace, set=_STORE_SET)
    finally:
        truncate_sets((_STORE_SET,))
