"""REST API using only the standard library.

Run: python3 -m src.api   (listens on http://localhost:8000)

  GET  /health    -> status and model info
  POST /predict   -> {"tenure_months": 3, ...} returns churn risk
"""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from .features import FEATURES
from .model import get_model, predict


class Handler(BaseHTTPRequestHandler):
    def _send(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            model = get_model()
            self._send(200, {"status": "ok", "trees": len(model.trees),
                             "features": FEATURES})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/predict":
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            customer = json.loads(self.rfile.read(length) or b"{}")
            self._send(200, predict(customer))
        except (ValueError, json.JSONDecodeError) as error:
            self._send(400, {"error": str(error)})

    def log_message(self, *args):  # keep the console quiet
        pass


if __name__ == "__main__":
    print("Churn predictor API on http://localhost:8000")
    HTTPServer(("localhost", 8000), Handler).serve_forever()
