#!/usr/bin/env python3
"""Check skill metadata parsing in the actual Hermes image without network or model calls."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
PROBE = '''
import importlib.util, json, os, platform, tempfile
from pathlib import Path
with tempfile.TemporaryDirectory(prefix='ar12-runtime-check-') as home:
    os.environ['HERMES_HOME'] = home
    import run_agent
    from agent.skill_utils import parse_frontmatter
    spec = importlib.util.spec_from_file_location('skill_chat', '/skill/scripts/chat.py')
    chat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chat)
    content = Path('/skill/SKILL.md').read_text(encoding='utf-8-sig')
    expected = parse_frontmatter(content)[0]['description']
    actual = chat.read_skill_description()
    assert actual == expected and isinstance(actual, str) and actual.strip()
    print(json.dumps({'status':'passed','python':platform.python_version(),
                      'yaml_backend':'hermes_yaml','description_matches_skill':True},ensure_ascii=False))
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', default='ar12-hermes:configured')
    args = parser.parse_args()
    command = ['docker', 'run', '--rm', '--network', 'none', '--user', f'{os.getuid()}:{os.getgid()}',
               '--volume', f'{SKILL}:/skill:ro', '--workdir', '/opt/hermes',
               '--entrypoint', '/opt/hermes/.venv/bin/python', args.image, '-c', PROBE]
    try:
        result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', timeout=90, check=False)
        if result.returncode:
            print('Docker runtime check failed:', file=sys.stderr)
            print(result.stderr, file=sys.stderr)
            return 1
        report = json.loads(result.stdout.strip().splitlines()[-1])
        if report.get('status') != 'passed':
            raise ValueError('Unexpected check result')
        print(json.dumps(report, ensure_ascii=False))
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as error:
        print(f'Docker runtime check failed ({type(error).__name__}).', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
