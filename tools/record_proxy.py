"""A stand-in for the OpenAI API that RECORDS grading requests and never forwards them.

Point promptfoo's grader at it (`apiBaseUrl: http://127.0.0.1:<port>/v1`) to capture the exact
request bodies the real plugin sends, at zero cost: every call gets a canned pass verdict.

    python tools/record_proxy.py <port> <out.jsonl>
"""

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, OUT = int(sys.argv[1]), sys.argv[2]
LOCK = threading.Lock()
CANNED = json.dumps({"reason": "recorded, not graded", "pass": True, "score": 1})


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        body = self.rfile.read(int(self.headers.get("content-length", 0)))
        with LOCK, open(OUT, "a") as f:
            f.write(json.dumps({"path": self.path, "body": json.loads(body)}) + "\n")
        reply = json.dumps({
            "id": "rec", "object": "chat.completion", "created": 0, "model": "recorded",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": CANNED}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args):
        pass


ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
