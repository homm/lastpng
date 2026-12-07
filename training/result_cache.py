"""Persistent complete-PNG sizes keyed by image identity and SHA-256 of filters."""

import hashlib
import sqlite3
from threading import Lock


class ResultCache:
    def __init__(self, path):
        self.lock = Lock()
        self.ids = {}
        self.sizes = {}
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS files(
                id INTEGER PRIMARY KEY, path TEXT NOT NULL, source_sha BLOB NOT NULL,
                UNIQUE(path, source_sha));
            CREATE TABLE IF NOT EXISTS results(
                file_id INTEGER NOT NULL REFERENCES files(id),
                filters_sha BLOB NOT NULL, size INTEGER NOT NULL,
                PRIMARY KEY(file_id, filters_sha)) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value BLOB NOT NULL);
        """)

    def file_id(self, path, source_sha):
        key = (str(path), source_sha)
        if key not in self.ids:
            self.db.execute("INSERT OR IGNORE INTO files(path,source_sha) VALUES (?,?)", key)
            self.ids[key] = self.db.execute(
                "SELECT id FROM files WHERE path=? AND source_sha=?", key).fetchone()[0]
        return self.ids[key]

    def get(self, path, source_sha, tags):
        filters_sha = hashlib.sha256(tags).digest()
        with self.lock:
            key = self.file_id(path, source_sha), filters_sha
            if key not in self.sizes:
                result = self.db.execute("SELECT size FROM results WHERE file_id=? AND filters_sha=?", key).fetchone()
                if result:
                    self.sizes[key] = result[0]
            return self.sizes.get(key)

    def put(self, path, source_sha, tags, size):
        filters_sha = hashlib.sha256(tags).digest()
        with self.lock:
            key = self.file_id(path, source_sha), filters_sha
            if key not in self.sizes:
                inserted = self.db.execute("INSERT OR IGNORE INTO results VALUES (?,?,?)", (*key, int(size))).rowcount
                self.sizes[key] = int(size) if inserted else self.db.execute(
                    "SELECT size FROM results WHERE file_id=? AND filters_sha=?", key).fetchone()[0]

    def close(self):
        self.db.close()
