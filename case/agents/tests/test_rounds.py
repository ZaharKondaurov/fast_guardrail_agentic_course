"""Public feedback is a programmatic barrier between research rounds."""

import threading
import time

import pytest
from evaluator.search import Journal

from case.agents.rounds import RoundSearch, search_lock


def setup_search(tmp_path, *, limit=4, evaluate=None, research=None, plan=None):
    journal = Journal.create(tmp_path / 'journal.sqlite', max_solutions=limit)
    events = []
    lock = threading.Lock()

    def record(event, value):
        with lock:
            events.append((event, value))

    def planner(feedback, count, number):
        record('plan', [item['public'].copy() for item in feedback])
        if plan:
            return plan(feedback, count, number)
        return [{'hypothesis': f'round {number} idea {index}', 'parents': [],
                 'change': 'a test implementation'} for index in range(count)]

    def worker(task, directory):
        if research:
            research(task, directory)
        package = directory / 'candidate'
        package.mkdir(exist_ok=True)
        (package / 'solve.py').write_text(f'# {task["candidate_id"]}\n')
        record('researched', task['candidate_id'])
        return {'status': 'complete', 'summary': 'implemented',
                'resources': {'total_tokens': 0, 'seconds': 0, 'tokens_complete': True}}

    def evaluator(task, result, directory):
        record('public', task['candidate_id'])
        if evaluate:
            return evaluate(task, result, directory)
        return {'public': {'status': 'complete', 'score': 0.3}, 'review': 'approve',
                'train': {'f1': 0.99, 'p99_ms': 123}, 'operator_secret': 'hidden'}

    def controller():
        return RoundSearch(journal, tmp_path / 'rounds', planner, worker, evaluator,
                           round_size=2, conditions={'release_id': 'test-v1'})

    return controller, journal, events


def test_every_worker_and_public_result_precedes_the_next_plan(tmp_path):
    finished = threading.Event()

    def research(task, directory):
        if task['candidate_id'].endswith('-01'):
            assert finished.wait(5)
        else:
            finished.set()

    create, journal, events = setup_search(tmp_path, research=research)
    feedback = create().run()
    assert journal.status()['remaining_proposals'] == 0
    assert len(feedback) == 4
    assert [item['public']['score'] for item in feedback] == [0.3] * 4
    for item in feedback:
        assert 'train' not in item and 'operator_secret' not in item
    first_public = next(index for index, event in enumerate(events) if event[0] == 'public')
    assert sum(event[0] == 'researched' for event in events[:first_public]) == 2
    plans = [(index, payload) for index, (event, payload) in enumerate(events) if event == 'plan']
    assert len(plans) == 2
    index, public_feedback = plans[1]
    assert sum(event[0] == 'public' for event in events[:index]) == 2
    assert public_feedback == [{'status': 'complete', 'score': 0.3}] * 2


def test_official_evaluations_respect_a_single_execution_slot(tmp_path):
    slot = threading.Lock()

    def evaluate(*args):
        assert slot.acquire(blocking=False), 'Concurrent evaluations contend for benchmark CPU'
        try:
            time.sleep(0.02)
            return {'review': 'approve', 'public': {'status': 'complete', 'score': 0.4}}
        finally:
            slot.release()

    create, _, _ = setup_search(tmp_path, evaluate=evaluate)
    assert len(create().run()) == 4


def test_public_outage_blocks_planning_and_resume_does_not_repeat_finished_work(tmp_path):
    outage = True

    def evaluate(task, result, directory):
        if outage and task['candidate_id'].endswith('-02'):
            raise ConnectionError('public unavailable')
        return {'review': 'approve', 'public': {'status': 'complete', 'score': 0.2}}

    create, journal, events = setup_search(tmp_path, evaluate=evaluate)
    with pytest.raises(RuntimeError, match='incomplete'):
        create().run()
    assert sum(event[0] == 'plan' for event in events) == 1
    assert journal.status()['remaining_proposals'] == 2
    outage = False
    create().run()
    assert sum(event[0] == 'researched' for event in events) == 4
    assert sum(event == ('public', 'variant-r0001-01') for event in events) == 1
    assert journal.status()['remaining_proposals'] == 0


def test_registration_is_recovered_after_commit_before_round_receipt(tmp_path, monkeypatch):
    class Crash(BaseException):
        pass

    create, journal, events = setup_search(tmp_path, limit=2)
    propose = journal.propose
    crashed = False

    def interrupted(*args, **kwargs):
        nonlocal crashed
        result = propose(*args, **kwargs)
        if not crashed:
            crashed = True
            raise Crash()
        return result

    monkeypatch.setattr(journal, 'propose', interrupted)
    with pytest.raises(Crash):
        create().run()
    assert journal.status()['proposed'] == 1
    assert len(create().run()) == 2
    assert journal.status()['proposed'] == 2
    assert sum(event[0] == 'plan' for event in events) == 1
    assert sum(event[0] == 'researched' for event in events) == 2


def test_unscored_candidate_cannot_open_the_next_round(tmp_path):
    create, _, events = setup_search(
        tmp_path, evaluate=lambda *args: {'review': 'approve', 'public': {'status': 'running'}},
    )
    with pytest.raises(RuntimeError, match='incomplete'):
        create().run()
    assert sum(event[0] == 'plan' for event in events) == 1


def test_last_round_resumes_public_even_after_proposal_budget_is_spent(tmp_path):
    outage = True

    def evaluate(*args):
        if outage:
            raise ConnectionError('public unavailable')
        return {'review': 'approve', 'public': {'status': 'complete', 'score': 0.5}}

    create, journal, events = setup_search(tmp_path, limit=2, evaluate=evaluate)
    with pytest.raises(RuntimeError, match='incomplete'):
        create().run()
    assert journal.status()['remaining_proposals'] == 0
    outage = False
    assert len(create().run()) == 2
    assert sum(event[0] == 'plan' for event in events) == 1


def test_human_stop_prevents_new_public_checks_and_new_rounds(tmp_path):
    create, journal, events = setup_search(tmp_path)

    def research(task, directory):
        journal.stop('human requested stop')

    controller = create()
    original = controller.research

    def stopping_worker(task, directory):
        result = original(task, directory)
        research(task, directory)
        return result

    controller.research = stopping_worker
    controller.run()
    assert not any(event[0] == 'public' for event in events)
    assert sum(event[0] == 'plan' for event in events) == 1


def test_failed_preparation_consumes_a_slot_without_fabricating_a_public_score(tmp_path):
    create, journal, events = setup_search(tmp_path, limit=2)
    controller = create()
    original = controller.research

    def failed(task, directory):
        result = original(task, directory)
        result['status'] = 'failed'
        return result

    controller.research = failed
    feedback = controller.run()
    assert journal.status()['remaining_proposals'] == 0
    assert [row['public'] for row in feedback] == [{'status': 'skipped'}] * 2
    assert not any(event[0] == 'public' for event in events)


def test_planner_cannot_exceed_round_quota(tmp_path):
    create, journal, events = setup_search(tmp_path, plan=lambda *args: [{}] * 3)
    with pytest.raises(ValueError, match='exactly the requested'):
        create().run()
    assert journal.status()['remaining_proposals'] == 4
    assert not any(event[0] == 'researched' for event in events)


def test_two_controllers_cannot_manage_the_same_campaign(tmp_path):
    with (search_lock(tmp_path), pytest.raises(RuntimeError, match='Another round controller'),
          search_lock(tmp_path)):
        pytest.fail('A second controller acquired the campaign lock')


def test_changed_conditions_cannot_reuse_saved_public_rounds(tmp_path):
    create, _, _ = setup_search(tmp_path, limit=2)
    create().run()
    controller = create()
    controller.conditions = {'release_id': 'different'}
    with pytest.raises(ValueError, match='different campaign conditions'):
        controller.run()
