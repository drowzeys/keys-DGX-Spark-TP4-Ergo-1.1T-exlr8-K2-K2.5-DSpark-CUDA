#!/usr/bin/env python3
"""OpenAI-style HTTP front end for `tf-ergo-cuda serve` (rank 0's control port).

It renders the checkpoint's chat template, tokenizes, sends the ids to the ranks and turns the tokens that come
back into chat completions (streamed or whole). One request runs at a time; the others wait their turn.

  ergo_openai_pc.py --model-dir DIR [--ctl 127.0.0.1:8189] [--host 0.0.0.0] [--port 8401] [--name ergo]

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions.
Request fields read: messages | prompt, max_tokens | max_completion_tokens, temperature, top_p, top_k, seed, stop,
stream, stream_options.include_usage, tools (rendered by the template only), enable_thinking |
chat_template_kwargs.enable_thinking, cache_prompt (false: the ranks start this prompt cold). Text the model writes
before its end-of-thinking token is returned as `reasoning_content`.

Prompt cache: the ranks keep the last request's state and feed a prompt from the longest token prefix they hold
exactly (the engine's PCache); usage.prompt_tokens_details.cached_tokens says how many positions were reused, and
usage.timings.logits_hash hashes the first token's logits to compare cold and cached runs.
"""
import argparse
import json
import os
import random
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jinja2
import jinja2.ext
import jinja2.sandbox
from tokenizers import Tokenizer


class Model:
    def __init__(self, model_dir, ctl, name):
        self.name = name
        self.ctl = ctl
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        env = jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])

        def raise_exception(msg):
            raise jinja2.TemplateError(msg)

        env.globals["raise_exception"] = raise_exception
        env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False, **{k: kw[k] for k in kw if k in ("indent", "separators", "sort_keys")})
        with open(os.path.join(model_dir, "chat_template.jinja")) as f:
            self.template = env.from_string(f.read())
        gen = {}
        try:
            with open(os.path.join(model_dir, "generation_config.json")) as f:
                gen = json.load(f)
        except OSError:
            pass
        eos = gen.get("eos_token_id", 1)
        self.stop_ids = list(eos) if isinstance(eos, list) else [eos]
        self.temperature = float(gen.get("temperature", 1.0))
        self.top_p = float(gen.get("top_p", 1.0))
        self.top_k = int(gen.get("top_k", 0))
        self.think_end = self.tok.token_to_id("<ctrl2>")
        self.lock = threading.Lock()
        self.sock = None
        self.rbuf = b""

    def render(self, body):
        kwargs = dict(body.get("chat_template_kwargs") or {})
        if "enable_thinking" in body:
            kwargs["enable_thinking"] = bool(body["enable_thinking"])
        if body.get("reasoning_effort") == "none":
            kwargs["enable_thinking"] = False
        text = self.template.render(messages=body["messages"], tools=body.get("tools"), add_generation_prompt=True, **kwargs)
        return text, kwargs.get("enable_thinking", True)

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)

    # ---- control port (the caller holds self.lock)
    def _connect(self):
        if self.sock is None:
            host, port = self.ctl.rsplit(":", 1)
            self.sock = socket.create_connection((host, int(port)), timeout=10)
            self.sock.settimeout(None)
            self.rbuf = b""

    def _drop(self):
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
        self.sock = None

    def _line(self):
        while b"\n" not in self.rbuf:
            chunk = self.sock.recv(65536)
            if not chunk:
                raise ConnectionError("the ranks closed the control port")
            self.rbuf += chunk
        line, self.rbuf = self.rbuf.split(b"\n", 1)
        return line.decode()

    def generate(self, ids, max_new, temperature, top_p, top_k, seed, cache=True):
        """Yields ("tok", id) for each token, then ("end", reason, stats). Closing the generator early stops the ranks."""
        self._connect()
        if not cache:
            self.sock.sendall(b"FORGET\n")
        head = [max_new, repr(float(temperature)), top_k, repr(float(top_p)), seed, len(self.stop_ids), *self.stop_ids, len(ids)]
        self.sock.sendall(("GEN " + " ".join(str(x) for x in head) + " " + " ".join(map(str, ids)) + "\n").encode())
        ended = False
        try:
            while True:
                parts = self._line().split()
                if parts[0] == "TOK":
                    yield ("tok", int(parts[1]))
                elif parts[0] == "END":
                    ended = True
                    stats = dict(zip(("prompt_tokens", "held_tokens", "new_tokens", "prompt_ms", "decode_ms"), map(int, parts[2:7])))
                    if len(parts) > 7:
                        stats["logits_hash"] = parts[7]
                    yield ("end", parts[1], stats)
                    return
        except (OSError, ConnectionError):
            self._drop()
            raise
        finally:
            if not ended and self.sock is not None:
                # stop the ranks and read up to their END so the next request starts clean
                try:
                    self.sock.sendall(b"STOP\n")
                    while not self._line().startswith("END"):
                        pass
                except (OSError, ConnectionError):
                    self._drop()


class Splitter:
    """Tokens in, text pieces out: ("reasoning" | "content", text). Holds back an incomplete character and any tail
    that could be the start of a stop string."""

    def __init__(self, model, thinking, stops):
        self.m = model
        self.kind = "reasoning" if thinking else "content"
        self.ids = []
        self.sent = 0  # characters of this segment's text already given out
        self.stops = [s for s in stops if s]
        self.hit = False

    def _text(self):
        return self.m.decode(self.ids)

    def push(self, tok):
        out = []
        if self.kind == "reasoning" and tok == self.m.think_end:
            rest = self._text()[self.sent:]
            if rest:
                out.append(("reasoning", rest))
            self.kind, self.ids, self.sent = "content", [], 0
            return out
        self.ids.append(tok)
        text = self._text()
        if text.endswith("�"):
            return out
        end = len(text)
        if self.kind == "content":
            for s in self.stops:
                at = text.find(s, max(0, self.sent - len(s)))
                if at >= 0:
                    self.hit = True
                    end = min(end, at)
            if not self.hit:
                for s in self.stops:
                    for k in range(min(len(s) - 1, len(text)), 0, -1):
                        if text.endswith(s[:k]):
                            end = min(end, len(text) - k)
                            break
        if end > self.sent:
            out.append((self.kind, text[self.sent:end]))
            self.sent = end
        return out

    def flush(self):
        if self.hit:
            return []
        rest = self._text()[self.sent:]
        self.sent += len(rest)
        return [(self.kind, rest)] if rest else []


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    model = None
    api_key = None

    def log_message(self, fmt, *args):
        print("%s %s" % (time.strftime("%H:%M:%S"), fmt % args), flush=True)

    def _json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, code, msg):
        self._json(code, {"error": {"message": msg, "type": "invalid_request_error" if code < 500 else "server_error"}})

    def _allowed(self):
        if not self.api_key:
            return True
        return self.headers.get("Authorization", "") == "Bearer " + self.api_key

    def do_GET(self):
        if self.path == "/health":
            return self._json(200, {"status": "ok"})
        if not self._allowed():
            return self._error(401, "wrong or missing API key")
        if self.path == "/v1/models":
            return self._json(200, {"object": "list", "data": [{"id": self.model.name, "object": "model", "owned_by": "local"}]})
        self._error(404, "no such route")

    def do_POST(self):
        if not self._allowed():
            return self._error(401, "wrong or missing API key")
        chat = self.path == "/v1/chat/completions"
        if not chat and self.path != "/v1/completions":
            return self._error(404, "no such route")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            m = self.model
            if chat:
                text, thinking = m.render(body)
            else:
                text, thinking = body["prompt"], False
                if not isinstance(text, str):
                    raise ValueError("prompt must be one string")
            ids = m.encode(text)
            if not ids:
                raise ValueError("empty prompt")
            max_new = int(body.get("max_completion_tokens") or body.get("max_tokens") or 1024)
            temperature = float(body["temperature"]) if body.get("temperature") is not None else m.temperature
            top_p = float(body["top_p"]) if body.get("top_p") is not None else m.top_p
            top_k = int(body["top_k"]) if body.get("top_k") is not None else m.top_k
            seed = int(body["seed"]) & 0x7FFFFFFF if body.get("seed") is not None else random.getrandbits(31)
            stops = body.get("stop") or []
            stops = [stops] if isinstance(stops, str) else list(stops)
            stream = bool(body.get("stream"))
            usage_wanted = bool((body.get("stream_options") or {}).get("include_usage"))
            cache = body.get("cache_prompt", True) is not False
        except Exception as ex:  # a malformed request
            return self._error(400, "%s: %s" % (type(ex).__name__, ex))

        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        obj = "chat.completion" if chat else "text_completion"

        def chunk(delta, finish=None, usage=None):
            c = {"id": rid, "object": obj + ".chunk" if chat else obj, "created": created, "model": m.name, "choices": []}
            if delta is not None or finish is not None:
                ch = {"index": 0, "finish_reason": finish}
                if chat:
                    ch["delta"] = delta or {}
                else:
                    ch["text"] = (delta or {}).get("content", "")
                c["choices"].append(ch)
            if usage is not None:
                c["usage"] = usage
            return ("data: " + json.dumps(c) + "\n\n").encode()

        with m.lock:
            split = Splitter(m, thinking, stops)
            pieces = {"reasoning": [], "content": []}
            finish, stats, n_new = "length", {}, 0
            gen = m.generate(ids, max(1, max_new), temperature, top_p, top_k, seed, cache)
            try:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if chat:
                        self.wfile.write(chunk({"role": "assistant", "content": ""}))
                        self.wfile.flush()

                def emit(parts):
                    for kind, text in parts:
                        pieces[kind].append(text)
                        if stream:
                            self.wfile.write(chunk({"reasoning_content" if kind == "reasoning" else "content": text}))
                            self.wfile.flush()

                for ev in gen:
                    if ev[0] == "tok":
                        n_new += 1
                        emit(split.push(ev[1]))
                        if split.hit:
                            finish = "stop"
                            break
                    else:
                        finish = {"stop": "stop", "length": "length", "context": "length", "cancel": "stop"}.get(ev[1], "stop")
                        stats = ev[2]
                emit(split.flush())
            except (BrokenPipeError, ConnectionResetError):
                gen.close()  # the client went away: stop the ranks
                return
            except ConnectionError as ex:
                if not stream:
                    return self._error(503, str(ex))
                return
            finally:
                gen.close()
        usage = {"prompt_tokens": len(ids), "completion_tokens": n_new, "total_tokens": len(ids) + n_new}
        if stats:
            usage["timings"] = stats
            usage["prompt_tokens_details"] = {"cached_tokens": stats.get("held_tokens", 0)}
        if stream:
            self.wfile.write(chunk({}, finish))
            if usage_wanted:
                self.wfile.write(chunk(None, None, usage))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True
            return
        content = "".join(pieces["content"])
        if chat:
            msg = {"role": "assistant", "content": content}
            if pieces["reasoning"]:
                msg["reasoning_content"] = "".join(pieces["reasoning"])
            choice = {"index": 0, "message": msg, "finish_reason": finish}
        else:
            choice = {"index": 0, "text": content, "finish_reason": finish}
        self._json(200, {"id": rid, "object": obj, "created": created, "model": m.name, "choices": [choice], "usage": usage})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--ctl", default="127.0.0.1:8189")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8401)
    ap.add_argument("--name", default="ergo")
    a = ap.parse_args()
    Handler.model = Model(a.model_dir, a.ctl, a.name)
    Handler.api_key = os.environ.get("ERGO_API_KEY") or None
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    print("ergo front end on %s:%d, ranks at %s" % (a.host, a.port, a.ctl), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
