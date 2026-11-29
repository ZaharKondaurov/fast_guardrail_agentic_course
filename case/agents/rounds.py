"""Persisted research rounds with a public-evaluation barrier before every new plan."""

import fcntl
import json
import math
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

from evaluator.client import ClientError, pack_candidate
from evaluator.search import Resources


@contextmanager
def search_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'controller.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another round controller is running for this campaign') from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def public_feedback(task):
    """Pass candidate references and public scores, never detailed evaluation records."""
    result = task['evaluation']
    return {
        'candidate_id': task['candidate_id'], 'parents': task['parents'],
        'hypothesis': task['hypothesis'], 'implementation': task['implementation'],
        'summary': task['research']['summary'], 'review': result['review'],
        'public': result['public'],
    }


def validate_evaluation(result):
    public = result.get('public', {})
    status = public.get('status')
    if result.get('review') == 'approve':
        if status == 'failed' and set(public) == {'status'}:
            return
        score = public.get('score')
        if (status == 'complete' and set(public) == {'status', 'score'}
                and type(score) in (int, float) and math.isfinite(score)):
            return
    elif result.get('review') in {'reject', 'preparation_failed'}:
        if public == {'status': 'skipped'}:
            return
    raise ValueError('Every approved candidate needs a terminal public score or evaluation failure')


class RoundSearch:
    def __init__(self, journal, directory, plan, research, evaluate, *, round_size=3,
                 conditions=None, initial_tasks=()):
        if type(round_size) is not int or round_size < 1:
            raise ValueError('round_size must be a positive integer')
        self.journal = journal
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.plan = plan
        self.research = research
        self.evaluate = evaluate
        self.round_size = round_size
        self.conditions = conditions or {}
        self.initial_tasks = list(initial_tasks)

    def _new_round(self, number, feedback):
        if number == 0:
            tasks = self.initial_tasks
        else:
            count = min(self.round_size, self.journal.status()['remaining_proposals'])
            hypotheses = self.plan(feedback, count, number)
            if not isinstance(hypotheses, list) or len(hypotheses) != count:
                raise ValueError('Planner must return exactly the requested number of hypotheses')
            existing = {item['candidate_id'] for item in self.journal.export()['candidates']}
            tasks = []
            for index, hypothesis in enumerate(hypotheses, 1):
                if (set(hypothesis) != {'hypothesis', 'parents', 'change'}
                        or any(not isinstance(hypothesis[key], str) or not hypothesis[key].strip()
                               for key in ('hypothesis', 'change'))
                        or not isinstance(hypothesis['parents'], list)
                        or any(not isinstance(parent, str) or parent not in existing
                               for parent in hypothesis['parents'])
                        or len(set(hypothesis['parents'])) != len(hypothesis['parents'])):
                    raise ValueError('Invalid hypothesis or parent IDs')
                tasks.append({**hypothesis, 'candidate_id': f'variant-r{number:04d}-{index:02d}'})
        return {'number': number, 'conditions': self.conditions, 'phase': 'research', 'tasks': tasks}

    def _parallel(self, state, path, phase, callback):
        key = 'research' if phase == 'research' else 'evaluation'
        pending = [task for task in state['tasks'] if key not in task]
        errors = []

        def execute(task):
            if self.journal.status()['stopped']:
                return None
            directory = self.directory / f'round-{state["number"]:04d}' / task['candidate_id']
            directory.mkdir(parents=True, exist_ok=True)
            if phase == 'research':
                return callback(task, directory)
            return callback(task, task['research'], directory)

        # Official evaluators have one execution slot; avoid train/public CPU contention.
        workers = self.round_size if phase == 'research' else 1
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(execute, task): task for task in pending}
            for future in as_completed(futures):
                task = futures[future]
                try:
                    result = future.result()
                    if result is None and self.journal.status()['stopped']:
                        continue
                    if not isinstance(result, dict):
                        raise TypeError('Round worker must return a JSON object')
                    if phase == 'research':
                        if (result.get('status') not in {'complete', 'failed'}
                                or not isinstance(result.get('summary'), str)):
                            raise ValueError('Researcher must return complete/failed and a summary')
                    else:
                        validate_evaluation(result)
                    task[key] = result
                    task.pop('error', None)
                except Exception as error:  # noqa: BLE001 -- persist and drain every running worker.
                    task['error'] = f'{type(error).__name__}: {error}'
                    errors.append(task['candidate_id'])
                save(path, state)
        if errors and not self.journal.status()['stopped']:
            raise RuntimeError(f'Round {state["number"]} incomplete: {", ".join(errors)}; resume it')

    def _register(self, state, path):
        for task in state['tasks']:
            if self.journal.status()['stopped']:
                return
            directory = self.directory / f'round-{state["number"]:04d}' / task['candidate_id']
            package = directory / 'candidate'
            result = task['research']
            if result['status'] == 'complete':
                try:
                    pack_candidate(task['candidate_id'], package)
                except ClientError:
                    result.update(status='failed', summary='Researcher did not produce a valid standalone package')
            if result['status'] == 'failed':
                if not package.is_dir() or package.is_symlink():
                    package = directory / 'failed-package'
                package.mkdir(exist_ok=True)
                if not any(package.iterdir()):
                    (package / 'preparation-error.txt').write_text(result['summary'])
            task['implementation'] = str(package)
            existing = next((item for item in self.journal.export()['candidates']
                             if item['candidate_id'] == task['candidate_id']), None)
            if existing is None:
                self.journal.propose(
                    task['candidate_id'], package, parents=task['parents'],
                    hypothesis=task['hypothesis'], change=task['change'],
                    resources=Resources(**result['resources']),
                )
            elif (result['status'] == 'complete'
                  and existing['digest'] != pack_candidate(task['candidate_id'], package).digest()):
                raise ValueError('Research package differs from the registered snapshot')
            if result['status'] == 'failed':
                task['evaluation'] = {'review': 'preparation_failed', 'public': {'status': 'skipped'}}
            save(path, state)

    def run(self):
        feedback = []
        paths = sorted(self.directory.glob('round-*.json'))
        if not paths and self.initial_tasks and not self.journal.status()['stopped']:
            path = self.directory / 'round-0000.json'
            save(path, self._new_round(0, feedback))
            paths.append(path)
        number = 1
        while True:
            for path in paths:
                state = json.loads(path.read_text())
                if state['conditions'] != self.conditions:
                    raise ValueError('Round belongs to different campaign conditions')
                number = max(number, state['number'] + 1)
                if state['phase'] != 'complete':
                    if self.journal.status()['stopped']:
                        return feedback
                    # Barrier 1: every researcher finishes before any public evaluation.
                    self._parallel(state, path, 'research', self.research)
                    if self.journal.status()['stopped']:
                        return feedback
                    self._register(state, path)
                    state['phase'] = 'evaluation'
                    save(path, state)
                    # Barrier 2: every eligible candidate finishes public before replanning.
                    self._parallel(state, path, 'evaluation', self.evaluate)
                    if self.journal.status()['stopped']:
                        return feedback
                    state['phase'] = 'complete'
                    save(path, state)
                for task in state['tasks']:
                    validate_evaluation(task['evaluation'])
                    feedback.append(public_feedback(task))
            if self.journal.status()['stopped'] or not self.journal.status()['remaining_proposals']:
                return feedback
            state = self._new_round(number, feedback)
            path = self.directory / f'round-{number:04d}.json'
            save(path, state)
            paths = [path]
