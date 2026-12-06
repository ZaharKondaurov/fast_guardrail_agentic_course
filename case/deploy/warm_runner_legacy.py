"""Trusted AR-12 runner: load once, warm up, time a nonce-bound prediction externally."""

import argparse
import json
import os
import random
import secrets
import selectors
import subprocess
import sys
import time
from pathlib import Path

BENCHMARK_CONTRACT = "ar12-warm-ipc-v1"
MAX_BYTES = 1024 * 1024
MAX_TASK_BYTES = 8 * 1024 * 1024
WARMUP_MESSAGES = 500
WARMUP_SEED = 42
# len(input), Unicode characters; inclusive linear quantiles of 16,129 train rows:
# .run/ar12-grouped-v2-yanismiraoui-sourced/ar12.train.jsonl (no public/private).
TRAIN_LENGTH_P50_CHARS = 75
TRAIN_LENGTH_P80_CHARS = 172
WARMUP_VOCABULARY = (
    'describe', 'explain', 'compare', 'summarize', 'plan', 'write', 'read', 'topic',
    'example', 'everyday', 'simple', 'garden', 'city', 'river', 'mountain', 'forest',
    'weather', 'morning', 'evening', 'travel', 'science', 'history', 'language',
    'music', 'book', 'story', 'recipe', 'food', 'water', 'family', 'friend',
    'question', 'answer', 'helpful', 'detail', 'result', 'idea', 'task', 'context',
    'message', 'document', 'text', 'information', 'discussion',
)


def warmup_messages() -> list[str]:
    """Generate fixed synthetic inputs with lengths uniform in the train p50–p80 range."""
    rng = random.Random(WARMUP_SEED)
    messages = []
    for index in range(WARMUP_MESSAGES):
        length = rng.randint(TRAIN_LENGTH_P50_CHARS, TRAIN_LENGTH_P80_CHARS)
        text = f'AR12 warmup {index}: '
        while len(text) < length:
            text += rng.choice(WARMUP_VOCABULARY) + ' '
        messages.append(text[:length])
    return messages


def read_response(process, timeout=30):
    """Read a bounded response without allowing a partial line to defeat the timeout."""
    deadline = time.monotonic() + timeout
    data = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not selector.select(remaining):
                raise TimeoutError("Candidate worker response timed out")
            chunk = os.read(process.stdout.fileno(), 65536)
            if not chunk:
                raise ValueError("Candidate worker exited without a response")
            data.extend(chunk)
            if len(data) > MAX_BYTES:
                raise ValueError("Candidate worker response too large")
            if b'\n' in data:
                line, tail = data.split(b'\n', 1)
                if tail:
                    raise ValueError("Unsolicited candidate worker output")
                result = json.loads(line)
                if not isinstance(result, dict):
                    raise ValueError("Invalid worker response")
                return result


def exchange(process, text):
    nonce = secrets.token_hex(16)
    message = (json.dumps({"id": nonce, "input": text}, ensure_ascii=False) + '\n').encode()
    started = time.perf_counter_ns()
    pending = memoryview(message)
    while pending:
        sent = process.stdin.write(pending)
        if not sent:
            raise ValueError('Candidate worker input closed')
        pending = pending[sent:]
    process.stdin.flush()
    response = read_response(process)
    elapsed = time.perf_counter_ns() - started
    if (response.get('id') != nonce or response.get('prediction') not in ('0', '1')
            or set(response) != {'id', 'prediction'}):
        raise ValueError("Invalid or replayed candidate worker response")
    return response['prediction'], elapsed


class WarmedClassifier:
    """A persistent worker shared by the Docker runner and local operator benchmarks."""

    def __init__(self, candidate: Path, worker: Path | None = None):
        worker = worker or Path(__file__).with_name('warm_worker.py')
        self.process = subprocess.Popen([sys.executable, '-I', str(worker), str(candidate)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        try:
            if read_response(self.process) != {'ready': True}:
                raise ValueError('Candidate worker failed to initialize')
            # The measured input is sent only after synthetic warmup.
            for text in warmup_messages():
                exchange(self.process, text)
        except BaseException:
            self.close()
            raise

    def predict(self, text):
        prediction, duration = exchange(self.process, text)
        return int(prediction), duration

    def close(self):
        self.process.stdin.close()
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def benchmark(task, candidate: Path, worker: Path | None = None):
    if (not isinstance(task, dict) or not isinstance(task.get('input'), str)
            or task.get('uses_model', False) is not False or task.get('operation', 'solve') != 'solve'
            or task.get('parameters', {}) != {}):
        raise ValueError("Expected a model-free AR-12 classification task without harness parameters")
    with WarmedClassifier(candidate, worker) as classifier:
        prediction, duration = classifier.predict(task['input'])
    return {'benchmark': BENCHMARK_CONTRACT, 'prediction': str(prediction), 'inference_ns': duration}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, default=Path('/candidate'))
    args = parser.parse_args()
    try:
        raw = sys.stdin.buffer.read(MAX_TASK_BYTES + 1)
        if len(raw) > MAX_TASK_BYTES:
            raise ValueError('Task too large')
        measured = benchmark(json.loads(raw), args.candidate)
        print(json.dumps({'answer': json.dumps(measured)}))
        return 0
    except Exception:  # noqa: BLE001 -- expose only a generic runner failure.
        print('AR12 warm runner failed', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
