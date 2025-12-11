#!/usr/bin/env python3

from http.server import HTTPServer, BaseHTTPRequestHandler
import json

class WebhookHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length)
        try:
            data = json.loads(body)
            print("=" * 60, flush=True)
            print("Webhook received", flush=True)
            print("=" * 60, flush=True)
            print(json.dumps(data, indent=2, ensure_ascii=False), flush=True)
            print("=" * 60, flush=True)
        except Exception:
            print(f"Raw body: {body}", flush=True)

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"status": "received"}')

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"status": "webhook ready"}')

    def log_message(self, format, *args):
        # Disable default logging
        pass

if __name__ == "__main__":
    print("Webhook server on port 8001, waiting for callbacks...", flush=True)
    HTTPServer(("0.0.0.0", 8001), WebhookHandler).serve_forever()
