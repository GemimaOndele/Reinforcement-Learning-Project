import os
import pytest
from src.scenefocus.history import HistoryStore, new_key, key_hash

def test_key_validation():
    key = new_key()
    assert len(key_hash(key)) == 64
    assert key_hash(key) != key_hash(new_key())
    with pytest.raises(ValueError):
        key_hash("invalid")

def test_postgres_persistence_and_isolation():
    dsn = os.getenv("SCENEFOCUS_TEST_DATABASE_URL")
    if not dsn:
        pytest.skip("Isolated PostgreSQL test database not configured")
    store = HistoryStore(dsn)
    store.initialize()
    a, b = new_key(), new_key()
    store.append(a, {"image":"private.jpg", "baseline":"forest", "steps":2})
    assert HistoryStore(dsn).recent(a) == [{"baseline":"forest","steps":2}]
    assert HistoryStore(dsn).recent(b) == []
