"""Small persistent store of (reviewer, product) pairs, so ring detection can use reviews of MANY products.

A browser extension sees one product page at a time; a review ring only shows up when the same accounts appear on several
products. Each analysis adds the reviewers it saw to this store; the graph module then looks at the neighbourhood of the
product being analysed.

PRIVACY AND SAFETY
  * Reviewer ids are never stored as received: they are replaced by a keyed hash (HMAC-SHA256 with a random secret kept in a
    key file next to the database, never committed). Without the key the stored values cannot be matched to display names.
  * Only the pair (hashed reviewer, product id) and the first-seen date are stored: no review text, no ratings, no user data.
  * Size is capped (MAX_EDGES); new pairs are refused beyond it. Ingestion can be switched off: DARAZ_GRAPH_INGEST=0.
  * Location: env DARAZ_GRAPH_STORE, default data/processed/graph_store.sqlite3 (git-ignored).
"""
import hmac
import hashlib
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Tuple

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PATH = ROOT / "data" / "processed" / "graph_store.sqlite3"
MAX_EDGES = 200_000


def default_path() -> Path:
    return Path(os.environ.get("DARAZ_GRAPH_STORE", DEFAULT_PATH))


def ingest_enabled() -> bool:
    return os.environ.get("DARAZ_GRAPH_INGEST", "1") != "0"


class GraphStore:
    def __init__(self, path=None, max_edges: int = MAX_EDGES):
        self.path = Path(path) if path else default_path()
        self.max_edges = max_edges
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._key = self._load_key()
        with closing(self._connect()) as con:
            con.execute("CREATE TABLE IF NOT EXISTS edges (reviewer TEXT NOT NULL, product TEXT NOT NULL, "
                        "first_seen TEXT NOT NULL, PRIMARY KEY (reviewer, product))")
            con.execute("CREATE INDEX IF NOT EXISTS idx_product ON edges(product)")
            con.commit()

    def _connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def _load_key(self) -> bytes:
        key_path = self.path.with_suffix(self.path.suffix + ".key")
        if not key_path.exists():
            key_path.write_text(os.urandom(32).hex())
            try:
                os.chmod(key_path, 0o600)
            except OSError:  # not supported on every file system (e.g. Windows)
                pass
        return bytes.fromhex(key_path.read_text().strip())

    def hash_id(self, reviewer_id: str) -> str:
        return hmac.new(self._key, reviewer_id.encode("utf-8"), hashlib.sha256).hexdigest()[:24]

    def add(self, product_id: str, reviewer_ids: Iterable[str]) -> int:
        """Add the reviewers of one product. Returns how many NEW pairs were stored."""
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        rows = {(self.hash_id(r), product_id, now) for r in reviewer_ids if r}
        with closing(self._connect()) as con:
            (n,) = con.execute("SELECT COUNT(*) FROM edges").fetchone()
            room = max(self.max_edges - n, 0)
            before = n
            for row in list(rows)[:room] if len(rows) > room else rows:
                con.execute("INSERT OR IGNORE INTO edges VALUES (?, ?, ?)", row)
            con.commit()
            (after,) = con.execute("SELECT COUNT(*) FROM edges").fetchone()
        return after - before

    def neighbourhood(self, product_id: str, max_edges: int = 8000) -> List[Tuple[str, str]]:
        """All stored pairs of the reviewers of `product_id` on OTHER products, plus the other reviewers of those products
        (so groups around the product can be seen). The product's own pairs are left out: the caller supplies them."""
        with closing(self._connect()) as con:
            reviewers = [r for (r,) in con.execute("SELECT reviewer FROM edges WHERE product = ?", (product_id,))]
            if not reviewers:
                return []
            marks = ",".join("?" * len(reviewers))
            first = con.execute(f"SELECT reviewer, product FROM edges WHERE reviewer IN ({marks}) AND product != ? LIMIT ?",
                                (*reviewers, product_id, max_edges)).fetchall()
            others = {p for _, p in first}
            if not others or len(first) >= max_edges:
                return first
            marks2 = ",".join("?" * len(others))
            second = con.execute(f"SELECT reviewer, product FROM edges WHERE product IN ({marks2}) AND product != ? LIMIT ?",
                                 (*others, product_id, max_edges - len(first))).fetchall()
        return list(dict.fromkeys(first + second))

    def stats(self) -> dict:
        with closing(self._connect()) as con:
            (n,) = con.execute("SELECT COUNT(*) FROM edges").fetchone()
            (r,) = con.execute("SELECT COUNT(DISTINCT reviewer) FROM edges").fetchone()
            (p,) = con.execute("SELECT COUNT(DISTINCT product) FROM edges").fetchone()
        return {"pairs": n, "reviewers": r, "products": p}
