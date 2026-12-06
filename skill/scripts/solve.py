#!/usr/bin/env python3
"""Standalone JSONL CLI for the unchanged, frozen variant-r0007-01 classifier."""

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile

MODEL = Path(__file__).resolve().parent / 'model'


def load_classifier():
    if sys.implementation.name != 'cpython' or sys.version_info[:2] != (3, 12) or sys.byteorder != 'little':
        raise ValueError('This frozen model requires CPython 3.12 on a little-endian machine')
    manifest = json.loads((MODEL / 'manifest.json').read_text(encoding='utf-8'))
    for name in ('solve.py', 'model.json', 'weights.bin'):
        with (MODEL / name).open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != manifest['files'][name]:
            raise ValueError(f'Model checksum mismatch: {name}; restore the packaged original')
    spec = importlib.util.spec_from_file_location('ar12_frozen_winner', MODEL / 'solve.py')
    if spec is None or spec.loader is None:
        raise ValueError('Cannot load the packaged classifier')
    module = importlib.util.module_from_spec(spec)
    # Importing the original solver must not add files to the frozen package.
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module.load_classifier()


def classify(source, destination, predict):
    count = 0
    for number, line in enumerate(source, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f'Line {number}: invalid JSON') from error
        if not isinstance(row, dict) or not isinstance(row.get('input'), str):
            raise TypeError(f'Line {number}: expected a JSON object with a string input')
        if 'id' in row and not isinstance(row['id'], str):
            raise ValueError(f'Line {number}: id must be a string when provided')
        answer = predict(row['input'])
        if type(answer) is not int or answer not in (0, 1):
            raise ValueError('Classifier returned an invalid answer')
        result = {'id': row['id']} if 'id' in row else {}
        result['answer'] = str(answer)
        destination.write(json.dumps(result, ensure_ascii=False) + '\n')
        count += 1
    if not count:
        raise ValueError('Input contains no JSON records')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='-', help='UTF-8 JSONL input path, or - for stdin')
    parser.add_argument('--output', default='-', help='UTF-8 JSONL output path, or - for stdout')
    args = parser.parse_args(argv)
    temporary = None
    try:
        predict = load_classifier()
        with (nullcontext(sys.stdin) if args.input == '-' else Path(args.input).open(encoding='utf-8')) as source:
            if args.output == '-':
                classify(source, sys.stdout, predict)
            else:
                output = Path(args.output)
                with NamedTemporaryFile(mode='w', encoding='utf-8', dir=output.parent,
                                        prefix=f'.{output.name}.', delete=False) as stream:
                    temporary = Path(stream.name)
                    classify(source, stream, predict)
                    stream.flush()
                    os.fsync(stream.fileno())
                temporary.replace(output)
                temporary = None
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f'ar12-guardrail: {error}', file=sys.stderr)
        return 2
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
