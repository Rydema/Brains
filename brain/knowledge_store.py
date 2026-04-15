"""
NeuroLinked Knowledge Store

SQLite-based knowledge database that stores actual text, facts, and observations
alongside the neural simulation. This is the memory system that makes the brain
useful as a real knowledge management tool.

Every input to the brain (from Claude, dashboard, screen, etc.) gets stored here
with full text, timestamps, source, and auto-extracted tags. Knowledge can be
searched, recalled by topic, and retrieved by Claude via MCP tools.
"""

import os
import re
import sqlite3
import time
import json
import threading


class KnowledgeStore:
    """Persistent knowledge database using SQLite with full-text search."""

    def __init__(self, db_path=None):
        if db_path is None:
            brain_state_dir = os.path.join(os.path.dirname(__file__), "..", "brain_state")
            os.makedirs(brain_state_dir, exist_ok=True)
            db_path = os.path.join(brain_state_dir, "knowledge.db")

        self.db_path = os.path.abspath(db_path)
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self):
        """Create tables if they don't exist."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            c = conn.cursor()

            # Main knowledge table
            c.execute("""
                CREATE TABLE IF NOT EXISTS knowledge (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    source TEXT DEFAULT 'unknown',
                    tags TEXT DEFAULT '',
                    timestamp REAL NOT NULL,
                    neural_fingerprint TEXT DEFAULT '',
                    metadata TEXT DEFAULT '{}'
                )
            """)

            # Full-text search index
            try:
                c.execute("""
                    CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts
                    USING fts5(text, tags, source, content=knowledge, content_rowid=id)
                """)
            except sqlite3.OperationalError:
                # FTS5 not available, fall back to basic LIKE queries
                self._fts_available = False
            else:
                self._fts_available = True

            # Triggers to keep FTS in sync
            if self._fts_available:
                c.execute("""
                    CREATE TRIGGER IF NOT EXISTS knowledge_ai AFTER INSERT ON knowledge BEGIN
                        INSERT INTO knowledge_fts(rowid, text, tags, source)
                        VALUES (new.id, new.text, new.tags, new.source);
                    END
                """)
                c.execute("""
                    CREATE TRIGGER IF NOT EXISTS knowledge_ad AFTER DELETE ON knowledge BEGIN
                        INSERT INTO knowledge_fts(knowledge_fts, rowid, text, tags, source)
                        VALUES ('delete', old.id, old.text, old.tags, old.source);
                    END
                """)

            conn.commit()
            conn.close()

    def store(self, text: str, source: str = "unknown", tags: list = None,
              neural_fingerprint: dict = None, metadata: dict = None) -> int:
        """
        Store a piece of knowledge.

        Args:
            text: The full text content to store
            source: Where it came from (claude, user, dashboard, screen)
            tags: Optional list of topic tags (auto-extracted if not provided)
            neural_fingerprint: Which brain regions fired when processing this
            metadata: Any additional metadata

        Returns:
            The ID of the stored entry
        """
        if not text or not text.strip():
            return -1

        if tags is None:
            tags = self._auto_extract_tags(text)

        tags_str = ",".join(tags) if tags else ""
        fp_str = json.dumps(neural_fingerprint) if neural_fingerprint else ""
        meta_str = json.dumps(metadata) if metadata else "{}"

        with self._lock:
            conn = sqlite3.connect(self.db_path)
            c = conn.cursor()
            c.execute("""
                INSERT INTO knowledge (text, source, tags, timestamp, neural_fingerprint, metadata)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (text.strip(), source, tags_str, time.time(), fp_str, meta_str))
            entry_id = c.lastrowid
            conn.commit()
            conn.close()

        return entry_id

    def search(self, query: str, limit: int = 20) -> list:
        """
        Full-text search across all stored knowledge.

        Args:
            query: Search terms
            limit: Max results to return

        Returns:
            List of matching entries
        """
        if not query or not query.strip():
            return []

        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            c = conn.cursor()

            if self._fts_available:
                # Use FTS5 for fast full-text search
                try:
                    c.execute("""
                        SELECT k.* FROM knowledge k
                        JOIN knowledge_fts fts ON k.id = fts.rowid
                        WHERE knowledge_fts MATCH ?
                        ORDER BY rank
                        LIMIT ?
                    """, (query, limit))
                except sqlite3.OperationalError:
                    # Fall back to LIKE
                    c.execute("""
                        SELECT * FROM knowledge
                        WHERE text LIKE ? OR tags LIKE ?
                        ORDER BY timestamp DESC
                        LIMIT ?
                    """, (f"%{query}%", f"%{query}%", limit))
            else:
                c.execute("""
                    SELECT * FROM knowledge
                    WHERE text LIKE ? OR tags LIKE ?
                    ORDER BY timestamp DESC
                    LIMIT ?
                """, (f"%{query}%", f"%{query}%", limit))

            results = [dict(row) for row in c.fetchall()]
            conn.close()

        return self._format_results(results)

    def recall(self, topic: str, limit: int = 10) -> list:
        """
        Recall knowledge about a specific topic.
        Searches text, tags, and source fields.

        Args:
            topic: Topic to recall
            limit: Max results

        Returns:
            List of relevant entries, most recent first
        """
        if not topic or not topic.strip():
            return []

        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            c = conn.cursor()

            # Search across text and tags
            words = topic.strip().split()
            conditions = []
            params = []
            for word in words:
                conditions.append("(text LIKE ? OR tags LIKE ?)")
                params.extend([f"%{word}%", f"%{word}%"])

            where_clause = " AND ".join(conditions)
            c.execute(f"""
                SELECT * FROM knowledge
                WHERE {where_clause}
                ORDER BY timestamp DESC
                LIMIT ?
            """, params + [limit])

            results = [dict(row) for row in c.fetchall()]
            conn.close()

        return self._format_results(results)

    def recent(self, limit: int = 20) -> list:
        """Get the most recent knowledge entries."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            c = conn.cursor()
            c.execute("""
                SELECT * FROM knowledge
                ORDER BY timestamp DESC
                LIMIT ?
            """, (limit,))
            results = [dict(row) for row in c.fetchall()]
            conn.close()

        return self._format_results(results)

    def get_by_source(self, source: str, limit: int = 50) -> list:
        """Get knowledge entries from a specific source."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            c = conn.cursor()
            c.execute("""
                SELECT * FROM knowledge
                WHERE source = ?
                ORDER BY timestamp DESC
                LIMIT ?
            """, (source, limit))
            results = [dict(row) for row in c.fetchall()]
            conn.close()

        return self._format_results(results)

    def get_tags(self) -> list:
        """Get all unique tags with counts."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            c = conn.cursor()
            c.execute("SELECT tags FROM knowledge WHERE tags != ''")
            rows = c.fetchall()
            conn.close()

        tag_counts = {}
        for row in rows:
            for tag in row[0].split(","):
                tag = tag.strip()
                if tag:
                    tag_counts[tag] = tag_counts.get(tag, 0) + 1

        return sorted(
            [{"tag": t, "count": c} for t, c in tag_counts.items()],
            key=lambda x: x["count"],
            reverse=True
        )

    def get_stats(self) -> dict:
        """Get knowledge store statistics."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            c = conn.cursor()

            c.execute("SELECT COUNT(*) FROM knowledge")
            total = c.fetchone()[0]

            c.execute("SELECT COUNT(DISTINCT source) FROM knowledge")
            sources = c.fetchone()[0]

            c.execute("SELECT source, COUNT(*) FROM knowledge GROUP BY source")
            by_source = {row[0]: row[1] for row in c.fetchall()}

            c.execute("SELECT MIN(timestamp), MAX(timestamp) FROM knowledge")
            row = c.fetchone()
            first_entry = row[0]
            last_entry = row[1]

            conn.close()

        return {
            "total_entries": total,
            "sources": by_source,
            "unique_sources": sources,
            "first_entry": first_entry,
            "last_entry": last_entry,
            "tags": self.get_tags()[:20],
            "db_path": self.db_path,
        }

    def delete(self, entry_id: int) -> bool:
        """Delete a knowledge entry by ID."""
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            c = conn.cursor()
            c.execute("DELETE FROM knowledge WHERE id = ?", (entry_id,))
            deleted = c.rowcount > 0
            conn.commit()
            conn.close()
        return deleted

    def _auto_extract_tags(self, text: str) -> list:
        """Auto-extract topic tags from text."""
        text_lower = text.lower()
        tags = []

        # Extract capitalized words as potential topics/names (2+ chars)
        caps = re.findall(r'\b([A-Z][a-zA-Z]{2,})\b', text)
        for word in caps:
            if word.lower() not in {'the', 'this', 'that', 'with', 'from', 'have',
                                     'been', 'will', 'they', 'their', 'about', 'would',
                                     'could', 'should', 'which', 'where', 'there',
                                     'when', 'what', 'your', 'here', 'just', 'also',
                                     'into', 'some', 'than', 'then', 'very', 'each',
                                     'make', 'like', 'does', 'made', 'after', 'before'}:
                tags.append(word.lower())

        # Extract quoted phrases
        quotes = re.findall(r'"([^"]+)"', text)
        tags.extend([q.lower() for q in quotes if len(q) < 50])

        # Extract hashtags
        hashtags = re.findall(r'#(\w+)', text)
        tags.extend([h.lower() for h in hashtags])

        # Deduplicate while preserving order
        seen = set()
        unique_tags = []
        for tag in tags:
            if tag not in seen:
                seen.add(tag)
                unique_tags.append(tag)

        return unique_tags[:10]

    def _format_results(self, results: list) -> list:
        """Format database results for API responses."""
        formatted = []
        for r in results:
            entry = {
                "id": r["id"],
                "text": r["text"],
                "source": r["source"],
                "tags": [t.strip() for t in r["tags"].split(",") if t.strip()] if r["tags"] else [],
                "timestamp": r["timestamp"],
                "age": self._format_age(r["timestamp"]),
            }
            formatted.append(entry)
        return formatted

    @staticmethod
    def _format_age(timestamp):
        """Format a timestamp as human-readable age."""
        if not timestamp:
            return "unknown"
        age = time.time() - timestamp
        if age < 60:
            return f"{int(age)}s ago"
        elif age < 3600:
            return f"{int(age / 60)}m ago"
        elif age < 86400:
            return f"{int(age / 3600)}h ago"
        else:
            return f"{int(age / 86400)}d ago"
