"""Persistent, capability-isolated inspection metadata; never stores photos."""
import hashlib
import json
import re
import secrets

SCHEMA = """CREATE TABLE IF NOT EXISTS scenefocus_history (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    workspace_hash text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now(),
    payload jsonb NOT NULL
)"""
INDEX = """CREATE INDEX IF NOT EXISTS scenefocus_history_workspace
           ON scenefocus_history (workspace_hash, id DESC)"""

def new_key():
    return secrets.token_urlsafe(32)

def key_hash(key):
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{43}", key):
        raise ValueError("Clé d'historique invalide.")
    return hashlib.sha256(key.encode("ascii")).hexdigest()

class HistoryStore:
    def __init__(self, dsn):
        self.dsn = dsn
    def connect(self):
        import psycopg
        return psycopg.connect(self.dsn, connect_timeout=8)
    def initialize(self):
        with self.connect() as conn:
            conn.execute(SCHEMA)
            conn.execute(INDEX)
    def append(self, key, payload):
        # Exclude original filenames and image bytes from the cloud store.
        clean = {k:v for k,v in payload.items() if k != "image"}
        with self.connect() as conn:
            conn.execute("INSERT INTO scenefocus_history(workspace_hash,payload) VALUES (%s,%s::jsonb)",
                         (key_hash(key), json.dumps(clean, ensure_ascii=False, allow_nan=False)))
    def recent(self, key, limit=200):
        limit = max(1,min(int(limit),1000))
        with self.connect() as conn:
            rows = conn.execute("SELECT payload FROM scenefocus_history WHERE workspace_hash=%s ORDER BY id DESC LIMIT %s",
                                (key_hash(key),limit)).fetchall()
        return [row[0] for row in reversed(rows)]
