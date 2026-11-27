import json
import os
import time
import uuid
from contextlib import contextmanager

TRACE_FILE = os.environ.get("TRACE_FILE", "traces.jsonl")


class Tracer:
    def __init__(self, path=TRACE_FILE):
        self.path = path
        self.session_id = uuid.uuid4().hex[:8]
        self.turn = 0

    def next_turn(self):
        self.turn += 1

    def event(self, name, **fields):
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "session": self.session_id,
            "turn": self.turn,
            "event": name,
            **fields,
        }
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")

    @contextmanager
    def span(self, name, **fields):
        start = time.perf_counter()
        try:
            yield fields
            fields["outcome"] = "ok"
        except Exception as e:
            fields["outcome"] = "error"
            fields["error"] = type(e).__name__
            raise
        finally:
            fields["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
            self.event(name, **fields)
