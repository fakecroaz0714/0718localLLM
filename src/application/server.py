"""Loopback application server with a bounded, sequential inference queue."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import threading
from urllib.parse import parse_qs, urlsplit
import uuid

from src.application.service import AppError, ROOT, Workspace

LOG = logging.getLogger(__name__)
MAX_UPLOAD = 20 * 1024 * 1024


class Jobs:
    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="aeg-ml")
        self.slots = threading.BoundedSemaphore(4)
        self.lock = threading.Lock()
        self.items = {}

    def submit(self, action, *args):
        if not self.slots.acquire(blocking=False):
            raise AppError("The queue is full. Wait for the current task to finish.")
        job_id = uuid.uuid4().hex
        with self.lock:
            finished = [k for k, v in self.items.items() if v["status"] in {"done", "error"}]
            for key in finished[:-50]:
                del self.items[key]
            self.items[job_id] = {"id": job_id, "status": "queued"}

        def run():
            with self.lock:
                self.items[job_id]["status"] = "running"
            try:
                result = action(*args)
                with self.lock:
                    self.items[job_id].update(status="done", result=result)
            except Exception as exc:
                LOG.exception("Job failed: %s", job_id)
                error = str(exc) if isinstance(exc, AppError) else "Task failed. See the server terminal for details."
                with self.lock:
                    self.items[job_id].update(status="error", error=error)
            finally:
                self.slots.release()

        try:
            self.pool.submit(run)
        except Exception:
            self.slots.release()
            with self.lock:
                del self.items[job_id]
            raise
        return job_id

    def get(self, job_id):
        with self.lock:
            return dict(self.items[job_id]) if job_id in self.items else None


class AppServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, workspace):
        self.workspace = workspace
        self.jobs = Jobs()
        super().__init__(address, Handler)

    def server_close(self):
        super().server_close()
        self.jobs.pool.shutdown(wait=True)


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def send(self, status, value, mime="application/json; charset=utf-8"):
        data = json.dumps(value, allow_nan=False).encode() if mime.startswith("application/json") else value
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def trusted(self):
        hosts = {"127.0.0.1:" + str(self.server.server_port), "localhost:" + str(self.server.server_port)}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or origin in {"http://" + h for h in hosts})

    def do_GET(self):
        if not self.trusted():
            return self.send(403, {"error": "Local origin required."})
        parsed = urlsplit(self.path)
        path = parsed.path
        try:
            if path == "/api/connections":
                return self.send(200, self.server.workspace.connections.status())
            if path == "/api/tasks":
                from src.application.tasks import catalog

                return self.send(200, {"tasks": catalog(), "execution": "bounded arithmetic only",
                                       "desktop_control": "allowlisted app launch only; no internal app control"})
            if path == "/api/artifacts":
                return self.send(200, {"artifacts": self.server.workspace.artifacts.list()})
            if path.startswith("/api/artifacts/"):
                from src.application.artifacts import ArtifactError

                parts = path.split("/")
                revision_text = parse_qs(parsed.query).get("revision", [None])[0]
                try:
                    revision = int(revision_text) if revision_text else None
                    item = self.server.workspace.artifacts.get(parts[3], revision)
                    if len(parts) == 5 and parts[4] == "pdf":
                        return self.send(200, self.server.workspace.artifacts.pdf(item["id"], item["revision"]),
                                         "application/pdf")
                    if len(parts) == 5 and parts[4] == "text":
                        return self.send(200, item["content"].encode(), "text/plain; charset=utf-8")
                    if len(parts) != 4:
                        return self.send(404, {"error": "Saved output not found."})
                    return self.send(200, item)
                except (ArtifactError, ValueError) as exc:
                    return self.send(404, {"error": str(exc)})
            if path == "/api/health":
                return self.send(200, self.server.workspace.health())
            if path == "/api/documents":
                return self.send(200, {"documents": self.server.workspace.documents()})
            if path.startswith("/api/jobs/"):
                job = self.server.jobs.get(path.rsplit("/", 1)[-1])
                return self.send(200, job) if job else self.send(404, {"error": "Task not found."})
            if path.startswith("/api/pdf/"):
                doc_id = path.rsplit("/", 1)[-1]
                if len(doc_id) != 64 or any(c not in "0123456789abcdef" for c in doc_id):
                    return self.send(404, {"error": "Document not found."})
                return self.send(200, self.server.workspace.pdf(doc_id), "application/pdf")
            files = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/app.js": ("app.js", "application/javascript; charset=utf-8"),
                "/style.css": ("style.css", "text/css; charset=utf-8"),
            }
            if path in files:
                name, mime = files[path]
                return self.send(200, (ROOT / "ui/static" / name).read_bytes(), mime)
            if path == "/favicon.ico":
                return self.send(204, b"", "image/x-icon")
            return self.send(404, {"error": "Not found."})
        except AppError as exc:
            return self.send(404, {"error": str(exc)})
        except Exception:
            LOG.exception("GET failed")
            return self.send(500, {"error": "Request failed. See the server terminal."})

    def do_POST(self):
        if not self.trusted():
            return self.send(403, {"error": "Local origin required."})
        parsed = urlsplit(self.path)
        allowed_paths = {"/api/documents", "/api/chat", "/api/delete",
                         "/api/tasks", "/api/artifacts", "/api/calculate",
                         "/api/connections/launch", "/api/connections/whatsapp/draft"}
        if parsed.path not in allowed_paths:
            return self.send(404, {"error": "Not found."})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            limits = {"/api/documents": MAX_UPLOAD, "/api/artifacts": 128 * 1024}
            limit = limits.get(parsed.path, 32 * 1024)
            if length <= 0 or length > limit:
                return self.send(413, {"error": "Empty request or file exceeds the size limit."})
            if self.headers.get("Transfer-Encoding"):
                return self.send(400, {"error": "Chunked uploads are not supported."})
            body = self.rfile.read(length)
            if len(body) != length:
                return self.send(400, {"error": "Incomplete upload. Please retry."})
            if parsed.path == "/api/documents":
                name = parse_qs(parsed.query).get("name", ["document.pdf"])[0]
                name = name.replace("\\", "/").rsplit("/", 1)[-1]
                if not name.lower().endswith(".pdf") or not body.startswith(b"%PDF-") or len(name) > 200:
                    return self.send(400, {"error": "Choose a valid PDF with a filename under 200 characters."})
                job_id = self.server.jobs.submit(self.server.workspace.ingest, name, body)
            else:
                data = json.loads(body)
                if not isinstance(data, dict):
                    raise ValueError("Expected a JSON object.")
                if parsed.path == "/api/connections/launch":
                    app_id, url = data.get("app_id"), data.get("url")
                    if not isinstance(app_id, str) or (url is not None and not isinstance(url, str)):
                        raise ValueError("Choose a supported application and valid URL.")
                    return self.send(200, self.server.workspace.connections.launch(app_id, url))
                if parsed.path == "/api/connections/whatsapp/draft":
                    from src.application.connections import whatsapp_draft

                    return self.send(200, whatsapp_draft(data.get("phone"), data.get("message")))
                if parsed.path == "/api/calculate":
                    from src.application.calculator import run_calculation

                    return self.send(200, run_calculation(data.get("source")))
                if parsed.path == "/api/artifacts":
                    artifact_id = data.get("artifact_id")
                    metadata = {}
                    if artifact_id:
                        old = self.server.workspace.artifacts.get(artifact_id)
                        metadata = dict(old["metadata"], verification=None, citation_audit=None,
                                        edited_not_reverified=True)
                    item = self.server.workspace.artifacts.save(
                        data.get("title"), data.get("content"), metadata=metadata, artifact_id=artifact_id,
                        expected_revision=data.get("expected_revision"))
                    return self.send(200, item)
                if parsed.path == "/api/delete":
                    doc_id = data.get("document_id")
                    if not isinstance(doc_id, str) or len(doc_id) != 64:
                        raise ValueError("Invalid document ID.")
                    job_id = self.server.jobs.submit(self.server.workspace.delete, doc_id)
                else:
                    question, ids = data.get("question"), data.get("document_ids")
                    verify, model = data.get("verify", True), data.get("model")
                    retrieval = data.get("retrieval", "hybrid")
                    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 2000:
                        raise ValueError("Enter a question between 1 and 2,000 characters.")
                    task_type = data.get("task", "auto")
                    code_task = False
                    if parsed.path == "/api/tasks":
                        from src.application.tasks import resolve_task

                        task_type = resolve_task(question.strip(), task_type)
                        code_task = task_type in {"code", "edit", "app"}
                    if (
                        not isinstance(ids, list)
                        or not (0 if code_task else 1) <= len(ids) <= 20
                        or not all(isinstance(i, str) and len(i) == 64 for i in ids)
                    ):
                        raise ValueError("Select between 1 and 20 indexed documents.")
                    if not isinstance(verify, bool) or not isinstance(model, str) or len(model) > 200:
                        raise ValueError("Select a local model and a valid verification setting.")
                    if retrieval not in {"hybrid", "adaptive"}:
                        raise ValueError("Unknown retrieval mode.")
                    mode = data.get("mode", "single")
                    large = data.get("large_model")
                    if mode not in {"single", "auto", "review", "compare"}:
                        raise ValueError("Unknown model mode.")
                    if large is not None and (not isinstance(large, str) or len(large) > 200):
                        raise ValueError("Invalid advanced model.")
                    args = [question.strip(), list(dict.fromkeys(ids)), verify, model, retrieval]
                    if mode != "single":
                        args.extend([mode, large])
                    if parsed.path == "/api/tasks":
                        args = [question.strip(), list(dict.fromkeys(ids)), verify, model, retrieval,
                                mode, large, task_type]
                        if task_type == "edit":
                            artifact_id = data.get("artifact_id")
                            revision = data.get("expected_revision")
                            if not isinstance(artifact_id, str) or type(revision) is not int or revision < 1:
                                raise ValueError("Load a saved output and choose a valid revision before AI editing.")
                            args.extend([artifact_id, revision])
                        job_id = self.server.jobs.submit(self.server.workspace.perform_task, *args)
                    else:
                        job_id = self.server.jobs.submit(self.server.workspace.ask, *args)
            return self.send(202, {"job_id": job_id})
        except AppError as exc:
            return self.send(429, {"error": str(exc)})
        except (ValueError, TypeError, UnicodeDecodeError) as exc:
            return self.send(400, {"error": str(exc)})
        except Exception:
            LOG.exception("POST failed")
            return self.send(500, {"error": "Request failed. See the server terminal."})


def main():
    parser = argparse.ArgumentParser(description="Run the local AEG-RAG application")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--state-dir", type=Path, default=ROOT / ".aeg_workspace")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    server = AppServer(("127.0.0.1", args.port), Workspace(args.state_dir))
    print(f"AEG-RAG running at http://127.0.0.1:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
