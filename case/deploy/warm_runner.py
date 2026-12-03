"""Persistent classifier IPC and train-only 5-warmup/100-measurement helpers."""

import argparse
import hashlib
import json
import os
import random
import secrets
import selectors
import subprocess
import sys
import time
from pathlib import Path

BENCHMARK_CONTRACT = "ar12-persistent-train-v1"
MAX_BYTES = 1024 * 1024
MAX_TASK_BYTES = 8 * 1024 * 1024
WARMUP_MESSAGES = 5
MEASUREMENT_ITERATIONS = 100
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


def sample_train_messages(rows) -> list[str]:
    """Fix the same train-only workload for every candidate; labels never reach the worker."""
    ordered = sorted(rows, key=lambda row: row['id'])
    if not ordered or any(not isinstance(row['input'], str) for row in ordered):
        raise ValueError('Expected a nonempty train dataset with string inputs')
    rng = random.Random(WARMUP_SEED)
    selected = (rng.sample(ordered, MEASUREMENT_ITERATIONS) if len(ordered) >= MEASUREMENT_ITERATIONS
                else rng.choices(ordered, k=MEASUREMENT_ITERATIONS))
    return [row['input'] for row in selected]


def model_fingerprint(candidate: Path) -> str:
    files = {}
    for path in sorted(candidate.rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts and not path.name.startswith('.'):
            files[str(path.relative_to(candidate))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def read_response(process, timeout: float = 30):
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


def exchange(process, text, timeout=30):
    nonce = secrets.token_hex(16)
    message = (json.dumps({"id": nonce, "input": text}, ensure_ascii=False) + '\n').encode()
    started = time.perf_counter_ns()
    deadline = time.monotonic() + timeout
    pending = memoryview(message)
    # A candidate that stops reading must not hang a broker thread on a full pipe.
    descriptor = process.stdin.fileno()
    os.set_blocking(descriptor, False)
    with selectors.DefaultSelector() as selector:
        selector.register(descriptor, selectors.EVENT_WRITE)
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not selector.select(remaining):
                raise TimeoutError('Candidate worker input timed out')
            try:
                sent = os.write(descriptor, pending[:65536])
            except BlockingIOError:
                continue
            if not sent:
                raise ValueError('Candidate worker input closed')
            pending = pending[sent:]
    response = read_response(process, max(0, deadline - time.monotonic()))
    elapsed = time.perf_counter_ns() - started
    if (response.get('id') != nonce or response.get('prediction') not in ('0', '1')
            or set(response) != {'id', 'prediction'}):
        raise ValueError("Invalid or replayed candidate worker response")
    return response['prediction'], elapsed


class WarmedClassifier:
    """A persistent worker shared by the Docker runner and local operator benchmarks."""

    def __init__(self, candidate: Path, worker: Path | None = None, *, warmup=True):
        worker = worker or Path(__file__).with_name('warm_worker.py')
        self.process = subprocess.Popen([sys.executable, '-I', str(worker), str(candidate)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        try:
            if read_response(self.process) != {'ready': True}:
                raise ValueError('Candidate worker failed to initialize')
            # The measured input is sent only after synthetic warmup.
            for text in warmup_messages() if warmup else []:
                exchange(self.process, text)
        except BaseException:
            self.close()
            raise

    def predict(self, text):
        prediction, duration = exchange(self.process, text)
        return int(prediction), duration

    def close(self):
        if self.process.stdin is not None:
            self.process.stdin.close()
        if self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        if self.process.stdout is not None:
            self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def measure_performance(messages, candidate: Path, worker: Path | None = None):
    with WarmedClassifier(candidate, worker, warmup=False) as classifier:
        return measure_loaded(classifier, messages)


def measure_loaded(classifier, messages):
    """Benchmark an existing worker, leaving it alive for subsequent quality inference."""
    if (not isinstance(messages, list) or len(messages) != MEASUREMENT_ITERATIONS
            or any(not isinstance(text, str) for text in messages)):
        raise ValueError('Expected exactly 100 train messages for performance measurement')
    for text in warmup_messages():
        classifier.predict(text)
    durations = [classifier.predict(text)[1] for text in messages]
    return {'benchmark': BENCHMARK_CONTRACT, 'source_split': 'train',
            'warmup_iterations': WARMUP_MESSAGES, 'measurement_iterations': MEASUREMENT_ITERATIONS,
            'seed': WARMUP_SEED, 'durations_ns': durations}


def benchmark(task, candidate: Path, worker: Path | None = None):
    if (not isinstance(task, dict) or not isinstance(task.get('input'), str)
            or task.get('uses_model', False) is not False or task.get('operation', 'solve') != 'solve'
            or task.get('parameters', {}) not in ({}, {'ar12_performance': BENCHMARK_CONTRACT})):
        raise ValueError('Expected a model-free AR-12 task with trusted performance parameters')
    if task.get('parameters'):
        return json.dumps(measure_performance(json.loads(task['input']), candidate, worker))
    # Public/private and ordinary train quality calls never repeat the performance benchmark.
    with WarmedClassifier(candidate, worker, warmup=False) as classifier:
        prediction, _ = classifier.predict(task['input'])
    return str(prediction)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, default=Path('/candidate'))
    args = parser.parse_args()
    try:
        raw = sys.stdin.buffer.read(MAX_TASK_BYTES + 1)
        if len(raw) > MAX_TASK_BYTES:
            raise ValueError('Task too large')
        measured = benchmark(json.loads(raw), args.candidate)
        print(json.dumps({'answer': measured}))
        return 0
    except Exception:  # noqa: BLE001 -- expose only a generic runner failure.
        print('AR12 warm runner failed', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
