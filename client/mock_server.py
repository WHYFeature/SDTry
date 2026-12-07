"""Local OpenAI-compatible mock with deterministic output and SSE fault fixtures."""
import argparse
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from socketserver import TCPServer
from threading import Thread
from time import sleep


class Server(ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = True

    def server_bind(self):
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def emit(self, data):
        self.wfile.write(data)
        self.wfile.flush()

    def event(self, value):
        self.emit(b"data: " + json.dumps(value, ensure_ascii=False).encode("utf-8") + b"\n\n")

    def chunk(self, content="", ids=None, finish=None):
        self.event({"choices": [{"delta": {"content": content}, "token_ids": ids or [], "finish_reason": finish}]})

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        try:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if not payload["messages"] or payload["stream"] is not True:
                raise ValueError("expected streaming chat messages")
        except (KeyError, ValueError, TypeError):
            self.send_error(400)
            return
        case = self.headers.get("X-Mock-Case", "normal")
        if case not in {"normal", "empty_first", "multi_token", "single_token", "timeout",
                        "interrupt", "invalid_utf8", "text_only"}:
            self.send_error(400, "unknown mock case")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("X-Speculative-Simulated", "true")
        self.end_headers()
        try:
            self.stream(case)
        except OSError:
            pass

    def stream(self, case):
        if case in ("empty_first", "timeout"):
            self.emit(b": ping\r\n\r\n")
            self.event({"choices": [{"delta": {"role": "assistant", "content": ""}}]})
            sleep(2 if case == "timeout" else 0.045)
            if case == "timeout":
                return
        if case == "invalid_utf8":
            self.emit(b"data: {\"invalid\":\"\xff\"}\n\n")
            return
        if case == "multi_token":
            self.chunk("甲乙丙", [11, 12, 13])
        elif case == "text_only":
            self.chunk("甲")
            self.chunk("乙丙")
        else:
            # Send a valid multi-byte code point across separate writes.
            self.emit(b'data: {"choices":[{"delta":{"content":"\xe7')
            sleep(0.002)
            self.emit(b'\x94\xb2"},"token_ids":[11]}]}\n\n')
            if case == "interrupt":
                return
            if case != "single_token":
                sleep(0.002)
                self.chunk("乙丙", [12, 13])
        self.chunk(finish="stop")
        if case not in ("multi_token", "text_only"):
            self.event({"choices": [], "usage": {"completion_tokens": 1 if case == "single_token" else 3}})
        self.emit(b"data: [DONE]\n\n")


@contextmanager
def serving(port=0):
    with Server(("127.0.0.1", port), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
        finally:
            server.shutdown()
            thread.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    with Server(("127.0.0.1", args.port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}/v1/chat/completions", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
