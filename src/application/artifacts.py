"""Versioned text artifacts and PDF exports; no arbitrary filesystem paths."""
from datetime import datetime, timezone
from html import escape
import io
import json
import sqlite3
import uuid


class ArtifactError(ValueError):
    pass


class ArtifactStore:
    def __init__(self, db):
        self.db = db
        with self.connect() as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS artifacts "
                         "(id TEXT, revision INTEGER, title TEXT, content TEXT, metadata TEXT, created TEXT, "
                         "PRIMARY KEY(id,revision))")

    def connect(self):
        return sqlite3.connect(self.db, timeout=15)

    def list(self):
        with self.connect() as conn:
            rows = conn.execute("SELECT id,MAX(revision),title FROM artifacts "
                                "GROUP BY id ORDER BY rowid DESC LIMIT 100")
            return [dict(id=r[0], revision=r[1], title=r[2]) for r in rows]

    def get(self, artifact_id, revision=None):
        if not isinstance(artifact_id, str) or len(artifact_id) != 32 or any(
                c not in "0123456789abcdef" for c in artifact_id):
            raise ArtifactError("Invalid artifact ID.")
        with self.connect() as conn:
            if revision is None:
                row = conn.execute("SELECT * FROM artifacts WHERE id=? ORDER BY revision DESC LIMIT 1",
                                   (artifact_id,)).fetchone()
            else:
                row = conn.execute("SELECT * FROM artifacts WHERE id=? AND revision=?",
                                   (artifact_id, revision)).fetchone()
        if row is None:
            raise ArtifactError("Saved output not found.")
        return dict(id=row[0], revision=row[1], title=row[2], content=row[3],
                    metadata=json.loads(row[4]), created=row[5])

    def save(self, title, content, metadata=None, artifact_id=None, expected_revision=None):
        if not isinstance(title, str) or not title.strip() or len(title) > 160:
            raise ArtifactError("Use a title between 1 and 160 characters.")
        if not isinstance(content, str) or not content.strip() or len(content.encode()) > 120000:
            raise ArtifactError("Output must be non-empty and at most 120 KB.")
        if artifact_id is not None:
            self.get(artifact_id)  # Validate the opaque ID; never accept paths.
        artifact_id = artifact_id or uuid.uuid4().hex
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            last = conn.execute("SELECT MAX(revision) FROM artifacts WHERE id=?", (artifact_id,)).fetchone()[0]
            if last is not None and expected_revision != last:
                raise ArtifactError("This output changed. Reload it before saving another revision.")
            revision = (last or 0) + 1
            conn.execute("INSERT INTO artifacts VALUES (?,?,?,?,?,?)",
                         (artifact_id, revision, title.strip(), content, json.dumps(metadata or {}),
                          datetime.now(timezone.utc).isoformat()))
        return self.get(artifact_id, revision)

    def pdf(self, artifact_id, revision=None):
        import pymupdf as fitz

        item = self.get(artifact_id, revision)
        lines = item["content"].splitlines()
        paragraphs = "".join("<p>" + escape(line) + "</p>" if line.strip() else "<p>&nbsp;</p>" for line in lines)
        metadata = item["metadata"]
        sources = metadata.get("evidence", [])
        source_text = "".join("<p>" + escape("[" + str(s.get("source_id")) + "] " +
                              str(s.get("filename")) + ", page " + str(s.get("page"))) + "</p>" for s in sources)
        status = (metadata.get("verification") or {}).get("status", "not verified")
        warnings = list(metadata.get("citation_warnings", []))
        if metadata.get("verification_error"):
            warnings.append(metadata["verification_error"])
        if metadata.get("edited_not_reverified"):
            warnings.append("Edited revision: content has not been reverified.")
        audit = metadata.get("citation_audit") or {}
        if audit.get("claims"):
            warnings.append("Citation audit flagged " + str(len(audit["claims"])) +
                            " claim(s). Original citations are unchanged; inspect alternative passages in the app.")
        elif audit.get("status") == "unavailable":
            warnings.append("Alternative-source citation audit was unavailable.")
        warning_text = "".join("<p>Warning: " + escape(str(w)) + "</p>" for w in warnings)
        html = ("<h1>" + escape(item["title"]) + "</h1><p>AEG-RAG | Revision " + str(item["revision"]) +
                " | Claim status: " + escape(status) + "</p>" + warning_text + paragraphs +
                ("<h2>Sources</h2>" + source_text if source_text else "") +
                "<p>AI-generated content. Check source passages and review warnings before relying on it.</p>")
        story = fitz.Story(html=html, user_css="body {font-size:11pt; line-height:1.4;} h1 {font-size:20pt;}")
        buffer = io.BytesIO()
        writer = fitz.DocumentWriter(buffer)
        rect = fitz.paper_rect("a4")
        try:
            for _ in range(100):
                device = writer.begin_page(rect)
                more, _ = story.place(rect + (45, 45, -45, -45))
                story.draw(device)
                writer.end_page()
                if not more:
                    break
            else:
                raise ArtifactError("Export exceeds 100 pages. Shorten the output.")
        finally:
            writer.close()
        document = fitz.open(stream=buffer.getvalue(), filetype="pdf")
        for number, page in enumerate(document, 1):
            page.insert_text((45, page.rect.height - 22), "AEG-RAG | Page " + str(number) +
                             " of " + str(len(document)), fontsize=8, color=(0.35, 0.4, 0.35))
        data = document.tobytes()
        document.close()
        return data
