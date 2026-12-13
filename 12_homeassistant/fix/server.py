# Serves a page with a Play button that plays last_played.mp3.
#   uv run fix/server.py [path/to/last_played.mp3]
# then open http://localhost:8765 and click Play.
import http.server
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MP3 = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "last_played.mp3"))
PAGE = os.path.join(HERE, "index.html")


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/audio"):
            if not os.path.exists(MP3):
                return self.send_error(404, "last_played.mp3 not found")
            with open(MP3, "rb") as f:
                return self.send_bytes(f.read(), "audio/mpeg")
        with open(PAGE, "rb") as f:
            self.send_bytes(f.read(), "text/html")

    def send_bytes(self, data, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")  # always send the newest file
        self.end_headers()
        self.wfile.write(data)


print("serving", MP3, "-> http://localhost:8765")
http.server.ThreadingHTTPServer(("0.0.0.0", 8765), Handler).serve_forever()
