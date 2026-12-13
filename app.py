"""Web server for the AI Scholarship Guidance Chatbot (zero external web framework dependencies)."""

from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import urlparse

from chatbot.engine import ScholarshipChatbot
from chatbot.guidance import OptionalLLMResponder

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


class SessionManager:
    """Thread-safe store of per-session ScholarshipChatbot instances."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: Dict[str, ScholarshipChatbot] = {}
        self._catalog_bot = ScholarshipChatbot(use_llm=False)

    def get(self, session_id: str) -> ScholarshipChatbot:
        key = (session_id or "default").strip() or "default"
        with self._lock:
            if key not in self._sessions:
                self._sessions[key] = ScholarshipChatbot(use_llm=True)
            return self._sessions[key]

    @property
    def catalog(self) -> ScholarshipChatbot:
        return self._catalog_bot


def make_handler(sessions: SessionManager) -> type[BaseHTTPRequestHandler]:
    """Build an HTTP request handler bound to a SessionManager."""

    class ChatbotRequestHandler(BaseHTTPRequestHandler):
        server_version = "ScholarAI/1.0"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep server output concise
            pass

        def _send_json(self, payload: Dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_file(self, file_path: Path) -> None:
            if not file_path.exists() or not file_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            mime, _ = mimetypes.guess_type(str(file_path))
            content = file_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def _read_json_body(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            return json.loads(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                self._send_file(STATIC_DIR / "index.html")
                return

            if path.startswith("/static/"):
                rel = path[len("/static/"):]
                candidate = (STATIC_DIR / rel).resolve()
                if STATIC_DIR.resolve() not in candidate.parents:
                    self.send_error(HTTPStatus.FORBIDDEN, "Access denied")
                    return
                self._send_file(candidate)
                return

            if path == "/api/health":
                self._send_json(
                    {
                        "status": "ok",
                        "llm_enabled": OptionalLLMResponder.is_configured(),
                        "scholarship_count": len(sessions.catalog.recommender.list_all()),
                    }
                )
                return

            if path == "/api/scholarships":
                self._send_json({"scholarships": sessions.catalog.recommender.list_all()})
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            try:
                body = self._read_json_body()
            except json.JSONDecodeError:
                self._send_json({"error": "Invalid JSON body"}, status=HTTPStatus.BAD_REQUEST)
                return

            session_id = str(body.get("session_id", "default"))
            bot = sessions.get(session_id)

            if path == "/api/chat":
                message = str(body.get("message", ""))
                resp = bot.reply(message)
                self._send_json(resp.to_dict())
                return

            if path == "/api/profile":
                profile_updates = body.get("profile", {})
                if not isinstance(profile_updates, dict):
                    self._send_json({"error": "profile must be an object"}, status=HTTPStatus.BAD_REQUEST)
                    return
                updated = bot.update_profile(profile_updates)
                self._send_json({"profile": updated})
                return

            if path == "/api/reset":
                resp = bot.reset()
                self._send_json(resp.to_dict())
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

    return ChatbotRequestHandler


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance."""
    sessions = SessionManager()
    return ThreadingHTTPServer((host, port), make_handler(sessions))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the AI Scholarship Guidance Chatbot Web Server.")
    parser.add_argument("--host", default="127.0.0.1", help="Host address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port number (default: 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    args = parser.parse_args()

    server = create_server(args.host, args.port)
    url = f"http://{args.host}:{server.server_port}"
    print(f"ScholarAI Web UI running at {url}")
    print("Press Ctrl+C to stop.")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down ScholarAI server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
