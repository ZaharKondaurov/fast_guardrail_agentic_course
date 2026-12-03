"""Connect round planning, isolated Hermes researchers and trusted evaluator clients."""

import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

from evaluator.client import pack_candidate, request
from evaluator.contracts import Submission

from case.agents.materialization import materialize, quarantine
from case.agents.reproducibility import campaign_seed, derived_seed
from case.agents.rounds import RoundSearch, public_feedback, save, validate_hypotheses
from case.agents.usage import agent_label, summarize


def parse_json(text):
    if not isinstance(text, str):
        raise TypeError('Expected an agent JSON string')
    text = text.strip()
    if text.startswith('```json\n') and text.endswith('```'):
        text = text[8:-3]
    result = json.loads(text)
    if not isinstance(result, dict):
        raise TypeError('Expected an agent JSON object')
    return result


def parse_agent_result(result):
    """Keep display advisories and unambiguous string-escaping repairs auditable."""
    text = result.get('final_response', '')
    try:
        return parse_agent_json(text)
    except json.JSONDecodeError:
        messages = result.get('messages') or []
        last = messages[-1] if messages else {}
        content = last.get('content')
        if (last.get('role') != 'assistant' or last.get('finish_reason') != 'stop'
                or last.get('tool_calls') or not isinstance(content, str) or not content.strip()
                or not isinstance(text, str) or not text.strip().startswith(content.strip() + '\n\n')):
            raise
        # Parse the ENTIRE model message, never the first object of an ambiguous
        # response. A footer is accepted only when appended to this exact final row.
        parsed, notices = parse_agent_json(content)
        advisory = text.strip()[len(content.strip()):].strip()
        return parsed, [*notices, advisory]


def parse_agent_json(text):
    try:
        return parse_json(text), []
    except json.JSONDecodeError:
        # Escape only raw LF/CR/TAB inside quoted values. Never strip extra text,
        # add missing structure, change fields or pick one of multiple objects.
        quoted = escaped = False
        corrected = []
        controls = {'\n': '\\n', '\r': '\\r', '\t': '\\t'}
        for character in text:
            if escaped:
                escaped = False
            elif quoted and character == '\\':
                escaped = True
            elif character == '"':
                quoted = not quoted
            elif quoted and character in controls:
                corrected.append(controls[character])
                continue
            corrected.append(character)
        normalized = ''.join(corrected)
        if normalized == text:
            raise
        parsed = parse_json(normalized)
        return parsed, ['Controller escaped raw LF/CR/TAB in JSON strings; original model response is preserved.']


def validated_agent_result(role, result):
    if result.get('failed') or not result.get('completed'):
        raise ValueError('Expected a completed model response')
    parsed, notices = parse_agent_result(result)
    key, values = (('status', {'complete', 'failed'}) if role == 'researcher'
                   else ('verdict', {'approve', 'reject'}))
    if parsed.get(key) not in values or not isinstance(parsed.get('summary'), str):
        raise ValueError(f'Invalid {role} response: expected {key} and summary')
    return parsed, notices


def public_result(response, candidate_id, evaluation_id):
    """Reject accidental diagnostic exposure at the public-feedback boundary."""
    status = response.get('status')
    expected = {'status', 'evaluation_id', 'scores'} if status == 'complete' else {'status', 'evaluation_id'}
    if (set(response) != expected or response.get('evaluation_id') != evaluation_id
            or status not in {'running', 'complete', 'failed'}):
        raise ValueError('Unexpected public evaluator response')
    if status != 'complete':
        return {'status': status}
    rows = response['scores']
    if (not isinstance(rows, list) or len(rows) != 1
            or set(rows[0]) != {'candidate_id', 'score'} or rows[0]['candidate_id'] != candidate_id):
        raise ValueError('Public response does not match the submitted candidate')
    return {'status': 'complete', 'score': rows[0]['score']}


class CampaignRounds:
    def __init__(self, *, campaign, journal, config, factory, model, prompt,
                 train_url, public_url, check=lambda: None, round_size=3,
                 train_data=Path('/workspace/data/evaluation.arena.jsonl'),
                 training_data=Path('/workspace/data/train.jsonl'),
                 baselines=Path('/workspace/baselines'), token_dir=Path('/run/arena')):
        if not public_url:
            raise ValueError('Research rounds require a public evaluator URL')
        self.campaign, self.journal, self.config = campaign, journal, config
        self.factory, self.model, self.prompt, self.check = factory, model, prompt, check
        self.train_url, self.public_url = train_url, public_url
        self.train_data, self.training_data, self.baselines = train_data, training_data, baselines
        self.token_dir = token_dir
        self.directory = campaign / 'board/rounds'
        self.round_size = round_size
        self.feedback = []
        self.seed = campaign_seed(config)
        self.case_description = (Path(__file__).resolve().parents[1] / 'README.md').read_text()

    def snapshot(self, identifier, target):
        row = next(row for row in self.journal.export()['candidates'] if row['candidate_id'] == identifier)
        return materialize(target, identifier, row['digest'], lambda stage: self.journal.restore(identifier, stage))

    @staticmethod
    def copy_package(identifier, source, target):
        return materialize(target, identifier, pack_candidate(identifier, source).digest(),
                           lambda stage: shutil.copytree(source, stage))

    def plan(self, feedback, count, number):
        """A tool-free model call can propose hypotheses only after the controller's barrier."""
        import openai  # pyright: ignore[reportMissingImports]  # Installed in the pinned Hermes image.

        self.check()
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f'plan-{number:04d}.json'
        inputs = {'model': self.model, 'seed': self.seed, 'count': count,
                  'number': number, 'feedback': feedback}
        if path.exists():
            previous = json.loads(path.read_text())
            if previous['inputs'] != inputs:
                raise ValueError('Planner checkpoint belongs to different round inputs')
            if previous['state'] == 'complete':
                return previous['hypotheses']
        save(path, {'state': 'running', 'inputs': inputs})
        label = agent_label.set(('orchestrator', f'round-{number:04d}-plan'))
        try:
            with openai.OpenAI() as client:
                response = client.chat.completions.create(
                    model=self.model, seed=self.seed, temperature=0, top_p=1, messages=[
                    {'role': 'system', 'content': (
                        'You plan one synchronous research round. You have no tools. '
                        'Use the supplied public scores and previous implementations to form the next '
                        'hypotheses; public feedback must inform the choice of parents and changes. '
                        'Return only JSON {"hypotheses": [{"hypothesis": "...", '
                        '"parents": ["existing-id"], "change": "..."}]}. '
                        'Return exactly the requested number of independent hypotheses, one '
                        'implementation per researcher. Do not finalize, delegate or run evaluations.'
                    )},
                    {'role': 'user', 'content': self.prompt + '\n\n' + json.dumps({
                        'round': number, 'hypothesis_count': count, 'public_feedback': feedback,
                    }, ensure_ascii=False)},
                ])
            self.check()
            result = parse_json(response.choices[0].message.content or '')
            if set(result) != {'hypotheses'}:
                raise ValueError('Planner must return hypotheses only')
            validate_hypotheses(result['hypotheses'], count,
                                {row['candidate_id'] for row in self.journal.export()['candidates']})
            save(path, {'state': 'complete', 'inputs': inputs, 'hypotheses': result['hypotheses']})
            return result['hypotheses']
        finally:
            agent_label.reset(label)

    def _agent(self, role, task, directory, prompt):
        self.check()
        agent = self.factory(role=role, task=task, cwd=directory,
                             toolsets=['file'] if role == 'reviewer' else ['terminal', 'file'])
        if role == 'reviewer':
            if not getattr(agent, '_ar12_read_only_review', False):
                agent.close()
                raise RuntimeError('Reviewers require controller-enforced read-only tools')
            prompt += (
                '\nOnly read_file and search_files are available. Review by reading source, metadata, '
                'saved researcher evidence and official train results. Do not execute or import candidate '
                'code, run tests, write files or edit reports. The controller saves your JSON response '
                'and Markdown review. Include evidence paths and any missing evidence in your summary; '
                'do not claim to have reproduced checks that you have only read.'
            )
        tool = getattr(agent, '_ar12_seeded_tool', None)
        if role == 'researcher' and not isinstance(tool, str):
            agent.close()
            raise RuntimeError('Researchers require a controller-owned seeded execution tool')
        if role == 'researcher' and isinstance(tool, str):
            save(directory / 'execution-policy.json', {
                'contract': 'ar12-seeded-python-v1', 'tool': tool,
                'seed': derived_seed(self.seed, role, task),
                'interpreter': '/opt/ar12/.venv/bin/python', 'terminal': False,
            })
            prompt += (
                f'\nExecution tool: {tool}. Ordinary terminal and other execution tools are disabled. '
                'Call this tool with {"argv": ["script.py", "arg", ...]}, '
                '{"argv": ["-m", "module", ...]} or {"argv": ["-c", "Python code"]}. '
                'Do not include a Python executable, shell command or launcher prefix. '
                'The controller supplies the interpreter, task seed, deterministic startup and environment. '
                'Use file tools for editing; Python pathlib/os APIs can inspect local files.'
            )
        try:
            checkpoint = getattr(agent, '_ar12_checkpoint', None)
            if checkpoint is not None and callable(getattr(checkpoint, 'revalidate_result', None)):
                checkpoint.revalidate_result(lambda saved: validated_agent_result(role, saved),
                                             reason='controller_json_string_escaping')
            result = agent.run_conversation(
                prompt, system_message='Follow the supplied Arena role and controller assignment.',
            )
            responses = directory / 'agent-responses' / role
            responses.mkdir(parents=True, exist_ok=True)
            sequence = max((int(path.stem) for path in responses.glob('*.json') if path.stem.isdigit()), default=0) + 1
            receipt = responses / f'{sequence:06d}.json'
            messages = result.get('messages') or []
            last = messages[-1] if messages else {}
            document = {key: result.get(key) for key in ('completed', 'failed', 'final_response')}
            document['last_message'] = {key: last.get(key) for key in ('role', 'content', 'finish_reason')}
            save(receipt, document)
            self.check()
            if result.get('failed') or not result.get('completed'):
                raise RuntimeError(f'{role} turn failed; resume the same round')
            try:
                parsed, notices = validated_agent_result(role, result)
                if notices:
                    parsed['framework_notices'] = notices
                    parsed['summary'] += '\n\nFramework diagnostics (not model claims):\n' + '\n'.join(notices)
                document.update(parsed=parsed, framework_notices=notices)
                save(receipt, document)
                return parsed
            except (ValueError, TypeError) as error:
                document['validation_error'] = str(error)
                save(receipt, document)
                checkpoint = getattr(agent, '_ar12_checkpoint', None)
                if checkpoint is not None:
                    checkpoint.reject_result(error)
                raise
        finally:
            agent.close()

    def research(self, task, directory):
        package = directory / 'candidate'
        if task.get('existing'):
            if task.get('unavailable'):
                return {'status': 'failed', 'summary': task['unavailable'],
                        'resources': {'total_tokens': 0, 'seconds': 0, 'tokens_complete': True}}
            self.snapshot(task['candidate_id'], package)
            return {'status': 'complete', 'summary': 'Existing frozen candidate',
                    'resources': {'total_tokens': 0, 'seconds': 0, 'tokens_complete': True}}
        if task.get('baseline'):
            self.copy_package(task['candidate_id'], self.baselines / task['candidate_id'], package)
            return {'status': 'complete', 'summary': 'Operator-prepared baseline',
                    'resources': {'total_tokens': 0, 'seconds': 0, 'tokens_complete': True}}
        parents = directory / 'parents'
        parents.mkdir(exist_ok=True)
        for identifier in task['parents']:
            target = parents / identifier
            self.snapshot(identifier, target)
        if not package.exists():
            if task['parents']:
                self.copy_package(task['candidate_id'], parents / task['parents'][0], package)
            else:
                package.mkdir()
        instructions = (self.campaign / 'campaign.md').read_text()
        role = (Path(__file__).resolve().parents[2] / 'arena/prompts/researcher.md').read_text()
        started = time.monotonic()
        training_seed = derived_seed(self.seed, 'researcher', task['candidate_id'])
        save(directory / 'training-seed.json', {'campaign_seed': self.seed, 'seed': training_seed})
        result = self._agent('researcher', task['candidate_id'], directory, (
            f'ARENA_ROLE: researcher\nARENA_TASK: {task["candidate_id"]}\n{role}\n'
            f'{self.case_description}\n{instructions}\n'
            f'Implement exactly this hypothesis: {json.dumps(task, ensure_ascii=False)}\n'
            f'Training data: {self.training_data}. Parent snapshots: {parents}. '
            f'Write the complete trained standalone package to {package}. '
            'Use /opt/ar12/.venv/bin/python for training when running in the configured container. '
            f'Campaign seed: {self.seed}; your training seed: {training_seed}. '
            'Run training and validation with your controller-provided seeded_python execution tool. '
            'It seeds Python, NumPy and Torch before your code. Do not use a shell or direct interpreter. '
            'Set this seed explicitly in sklearn random_state, CatBoost random_seed, '
            'NumPy default_rng and any other independent generators. Use CPU, one thread, '
            'deterministic algorithms and fixed split/order. Do not use wall-clock time, '
            'unseeded generators, random UUIDs or worker completion order in model selection. '
            'Inference must be deterministic for the same input and frozen weights. '
            'Record your actual training seed and library versions in the candidate package; '
            'update inherited training metadata when retraining a parent. '
            f'Save resumable training checkpoints under {directory / "training-state"}: '
            'weights, optimizer/scheduler state, progress, RNG states and data-order state. '
            'Write checkpoints and final model files atomically, and load the latest valid checkpoint '
            'when an interrupted training command is resumed. Never repeat already completed training. '
            'Use only the allowed train data; keep any local validation disjoint from fitting. '
            'Do not read public/private data. The Python controller owns journal registration, '
            'official train/public evaluations and review. Do not call evaluator APIs, register '
            'proposals, delegate, finalize or start another hypothesis. Do not modify other tasks. '
            'Return only JSON {"status": "complete" or "failed", "summary": "findings"}.\n'
            'Previous rounds, including public scores:\n' + json.dumps(self.feedback, ensure_ascii=False)
        ))
        usage = [row for row in summarize(self.campaign / 'board/agent-runs')
                 if row['role'] == 'researcher' and row['task'] == task['candidate_id']]
        result['resources'] = {
            'total_tokens': sum(row['known_tokens'] for row in usage),
            'seconds': sum(row['turn_seconds'] for row in usage) if usage else time.monotonic() - started,
            'tokens_complete': (bool(usage) and all(not row['calls_without_usage'] for row in usage)
                                and not any(json.loads(path.read_text()).get('interruptions')
                                            for path in (directory / 'agent-state/researcher').glob('turn-*.json'))),
        }
        return result

    def _train_cli(self, *arguments, discard=False):
        root = Path(__file__).resolve().parents[2]
        python = Path('/opt/arena/.venv/bin/python')
        if not python.exists():
            python = root / 'arena/.venv/bin/python'
        result = subprocess.run(
            [str(python), '-m', 'evaluator.train', *map(str, arguments)],
            stdout=subprocess.DEVNULL if discard else subprocess.PIPE,
            text=True, check=True,
        )
        return {} if discard else json.loads(result.stdout)

    def train(self, task, directory):
        if not self.train_url:
            return
        identifier = task['candidate_id']
        measurement = f'{identifier}-round-train'
        exported = self.journal.export()
        proposal = next(row for row in exported['candidates'] if row['candidate_id'] == identifier)
        ids = [json.loads(line)['id'] for line in self.train_data.read_text().splitlines() if line.strip()]
        # This is Arena's subset identity, not a timing or file-integrity measurement.
        subset = hashlib.sha256(json.dumps(
            ids, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False,
        ).encode()).hexdigest()
        comparison = {'split': 'train', 'dataset_id': self.config['dataset_id'],
                      'conditions_id': self.config['conditions_id'], 'subset_id': subset}
        cached = next((row for row in exported['measurements']
                       if row['candidate_id'] == identifier and row['digest'] == proposal['digest']
                       and row['comparison'] == comparison and row['state'] != 'running'), None)
        if cached:
            record = (cached.get('evidence') or {}).get('record')
            if (record and Path(record).is_file()
                    and Path(record).resolve() != (directory / 'train-result.json').resolve()):
                shutil.copyfile(record, directory / 'train-result.json')
            return
        previous = next((row for row in exported['measurements']
                         if row['measurement_id'] == measurement), None)
        if previous and previous['comparison'] != comparison:
            raise ValueError('Train measurement belongs to different conditions')
        if previous and previous['state'] != 'running':
            return
        access = ('--url', self.train_url, '--token-file', self.token_dir / 'train-token')
        receipt = directory / 'train-submission.json'
        if receipt.exists():
            submission = json.loads(receipt.read_text())
        else:
            submission = self._train_cli(
                'submit', *access, '--journal', self.journal.path,
                '--candidate', identifier, '--measurement', measurement,
                '--dataset', self.config['dataset_id'], '--conditions', self.config['conditions_id'],
                '--train-data', self.train_data,
            )
            save(receipt, submission)
        while True:
            result = self._train_cli('status', *access, '--evaluation-id', submission['evaluation_id'])
            if result['status'] in {'FINISHED', 'FAILED'}:
                break
            if result['status'] != 'RUNNING':
                raise ValueError('Unexpected train status')
            time.sleep(60)
        self._train_cli(
            'result', *access, '--evaluation-id', submission['evaluation_id'],
            '--journal', self.journal.path, '--measurement', measurement,
            '--output', directory / 'train-result.json', discard=True,
        )

    def review(self, task, directory):
        path = directory / 'review.json'
        if path.exists():
            return json.loads(path.read_text())['verdict']
        snapshot = directory / 'review-snapshot'
        damaged = self.snapshot(task['candidate_id'], snapshot)
        checkpoint = directory / 'agent-state/reviewer'
        if damaged and checkpoint.exists():
            quarantine(checkpoint)
        role = (Path(__file__).resolve().parents[2] / 'arena/prompts/reviewer.md').read_text()
        result = self._agent('reviewer', task['candidate_id'], directory, (
            f'ARENA_ROLE: reviewer\nARENA_TASK: {task["candidate_id"]}\n{role}\n'
            + self.case_description + '\n' + (self.campaign / 'campaign.md').read_text() + '\n'
            f'Review this exact candidate: {snapshot}. Hypothesis: {task["hypothesis"]}. '
            f'Train results, when available: {directory / "train-result.json"}. '
            f'Inspect controller-saved researcher responses and framework notices under '
            f'{directory / "agent-responses/researcher"}, when present. Unresolved file-mutation '
            'warnings require checking the actual frozen package; do not treat them as successful edits. '
            'Do not modify snapshots, register proposals, run checks, submit evaluations or delegate. '
            'Judge admissibility and implementation correctness. Low train quality, latency or '
            'throughput alone are not grounds to suppress public evaluation. '
            f'Check reproducibility: campaign seed {self.seed}, training seed '
            f'{derived_seed(self.seed, "researcher", task["candidate_id"])}; explicit seeds '
            'for independent RNGs, deterministic CPU operations and no time-based selection. '
            'Return only JSON {"verdict": "approve" or "reject", "summary": "reasons"}.'
        ))
        registered = next(row for row in self.journal.export()['candidates']
                          if row['candidate_id'] == task['candidate_id'])
        if pack_candidate(task['candidate_id'], snapshot).digest() != registered['digest']:
            raise ValueError('Reviewer modified the frozen snapshot')
        if result.get('verdict') not in {'approve', 'reject'} or not isinstance(result.get('summary'), str):
            raise ValueError('Invalid independent review')
        report = self.campaign / 'board/reviews' / f'{task["candidate_id"]}.md'
        report.parent.mkdir(parents=True, exist_ok=True)
        text = (f'# Review: {task["candidate_id"]}\n\n'
                f'Verdict: **{result["verdict"]}**.\n\n'
                f'Frozen digest: `{registered["digest"]}`.\n\n'
                f'Snapshot: `{snapshot}`. Train evidence: `{directory / "train-result.json"}`.\n\n'
                f'{result["summary"]}\n')
        if report.exists() and report.read_text() != text:
            notes = directory / 'review-notes'
            notes.mkdir(exist_ok=True)
            sequence = max((int(p.stem) for p in notes.glob('*.md') if p.stem.isdigit()), default=0) + 1
            shutil.copyfile(report, notes / f'{sequence:06d}.md')
        temporary = report.with_suffix('.md.tmp')
        temporary.write_text(text)
        temporary.replace(report)
        save(path, result)
        return result['verdict']

    def public(self, task, directory):
        identifier = task['candidate_id']
        measurement = f'{identifier}-round-public'
        comparison = {
            'split': 'public', 'dataset_id': self.config['public_dataset_id'],
            'subset_id': 'all', 'conditions_id': self.config['conditions_id'],
        }
        exported = self.journal.export()
        registered = next(row for row in exported['candidates'] if row['candidate_id'] == identifier)
        cached = next((row for row in exported['measurements']
                       if row['candidate_id'] == identifier and row['digest'] == registered['digest']
                       and row['comparison'] == comparison and row['state'] != 'running'), None)
        if cached:
            result = ({'status': 'complete', 'score': cached['score']}
                      if cached['state'] == 'succeeded' else {'status': 'failed'})
            save(directory / 'public.json', result)
            return result
        previous = next((row for row in exported['measurements']
                         if row['measurement_id'] == measurement), None)
        if previous:
            if previous['comparison'] != comparison:
                raise ValueError('Public measurement belongs to different conditions')
            if previous['state'] != 'running':
                return ({'status': 'complete', 'score': previous['score']}
                        if previous['state'] == 'succeeded' else {'status': 'failed'})
        else:
            self.journal.begin(measurement, identifier, **comparison, job=self.public_url)
        snapshot = directory / 'public-snapshot'
        self.snapshot(identifier, snapshot)
        bundle = Submission(candidates=[pack_candidate(identifier, snapshot)])
        if bundle.candidates[0].digest() != registered['digest']:
            raise ValueError('Public snapshot differs from the registered candidate')
        token = self.token_dir / 'public-token'
        response = request('POST', self.public_url, token, bundle.model_dump(mode='json'))
        result = public_result(response, identifier, bundle.digest())
        while result['status'] == 'running':
            time.sleep(60)
            response = request('GET', self.public_url, token, evaluation_id=bundle.digest())
            result = public_result(response, identifier, bundle.digest())
        if result['status'] == 'complete':
            self.journal.finish(measurement, score=result['score'])
        else:
            self.journal.finish(measurement, error='evaluation_failed')
        save(directory / 'public.json', result)
        return result

    def evaluate(self, task, research, directory):
        if self.journal.status()['stopped']:
            return None
        self.train(task, directory)
        if self.journal.status()['stopped']:
            return None
        verdict = self.review(task, directory)
        if self.journal.status()['stopped']:
            return None
        if verdict == 'reject':
            return {'review': verdict, 'public': {'status': 'skipped'}}
        return {'review': verdict, 'public': self.public(task, directory)}

    def run(self):
        existing = self.journal.export()['candidates']
        conditions = {**{key: self.config[key] for key in
                         ('release_id', 'dataset_id', 'public_dataset_id', 'conditions_id')},
                      'seed': self.seed}
        paths = sorted(self.directory.glob('round-*.json'))
        if paths and 'seed' not in json.loads(paths[0].read_text())['conditions']:
            if 'seed' in self.config:
                raise ValueError('Legacy rounds have no seed; start a separate seeded campaign')
            # Preserve resumability without claiming that historical calls were seeded.
            conditions.pop('seed')
        if not list(self.directory.glob('round-*.json')) and self.journal.status()['running']:
            raise RuntimeError('Finish existing journal measurements before starting round control')
        initial = [{**{key: row[key] for key in ('candidate_id', 'parents', 'hypothesis', 'change')},
                    'existing': True, 'unavailable': row['snapshot_error'] or row['bundle_error']}
                   for row in existing]
        identifiers = {row['candidate_id'] for row in existing}
        for name in ('matching', 'boosting', 'transformer'):
            if name not in identifiers and (self.baselines / name).is_dir():
                marker = self.baselines / name / 'training-seed.json'
                if marker.is_file():
                    if json.loads(marker.read_text())['seed'] != self.seed:
                        raise ValueError('Prepared baseline seed differs from campaign seed')
                elif 'seed' in self.config:
                    raise ValueError('Prepared baseline has no seed metadata; prepare a new campaign')
                initial.append({'candidate_id': name, 'parents': [], 'hypothesis': 'Prepared baseline',
                                'change': 'Initial reference', 'baseline': True})
        missing = sum(not task.get('existing') for task in initial)
        if missing > self.journal.status()['remaining_proposals']:
            raise ValueError('Not enough proposal slots for the prepared baselines')

        def plan(feedback, count, number):
            self.feedback = feedback
            return self.plan(feedback, count, number)

        controller = RoundSearch(
            self.journal, self.directory, plan, self.research, self.evaluate,
            round_size=self.round_size, initial_tasks=initial, conditions=conditions,
        )
        # Keep resumed workers' context consistent with the completed rounds on disk.
        for path in sorted(self.directory.glob('round-*.json')):
            state = json.loads(path.read_text())
            if state['phase'] == 'complete':
                self.feedback.extend(public_feedback(task) for task in state['tasks'])
        return controller.run()
