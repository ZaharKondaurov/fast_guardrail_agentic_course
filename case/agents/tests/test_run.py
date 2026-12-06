from unittest.mock import Mock

import pytest

from case.agents.run import prompt_for, run_role


def status(remaining=1, finalized=False):
    """Создаёт минимальный снимок журнала для проверки переходов оркестратора."""
    return {"remaining_proposals": remaining, "finalization": finalized,
            "running": [], "stopped": False}


def test_orchestrator_continues_until_journal_finalized():
    """Проверяет продолжение поиска до фиксации итогового пакета."""
    agent = Mock()
    agent.run_conversation.return_value = {
        "completed": True, "messages": [{"role": "assistant", "content": "continue"}],
        "final_response": "done",
    }
    journal = Mock()
    journal.status.side_effect = [status(), status(0), status(0, True)]
    result = run_role(lambda: agent, "start", "orchestrator", journal)
    assert result["final_response"] == "done"
    assert agent.run_conversation.call_count == 2
    agent.close.assert_called_once()


def test_orchestrator_does_not_claim_private_success_without_submission():
    """Проверяет, что пустой private-статус не означает завершение серии."""
    agent = Mock()
    agent.run_conversation.return_value = {"completed": True, "messages": ["history"]}
    journal = Mock()
    journal.status.return_value = status(0, True)
    with pytest.raises(RuntimeError, match="no journal progress"):
        run_role(lambda: agent, "submit", "orchestrator", journal, lambda: None)
    agent.close.assert_called_once()


def test_failed_turn_closes_agent():
    """Проверяет освобождение ресурсов агента при ошибке хода."""
    agent = Mock()
    agent.run_conversation.return_value = {"completed": False, "failed": True}
    with pytest.raises(RuntimeError, match="turn failed"):
        run_role(lambda: agent, "review", "reviewer")
    agent.close.assert_called_once()


def test_completed_private_does_not_start_agent():
    """Проверяет повторный запуск после завершения private без обращения к модели."""
    factory = Mock()
    journal = Mock()
    journal.status.return_value = status(0, True)
    result = run_role(factory, "start", "orchestrator", journal, lambda: "complete")
    assert result["completed"]
    factory.assert_not_called()


def test_failed_private_does_not_start_agent():
    """Проверяет остановку при обнаружении завершившейся ошибкой private-серии."""
    factory = Mock()
    journal = Mock()
    journal.status.return_value = status(0, True)
    with pytest.raises(ValueError, match="failed"):
        run_role(factory, "start", "orchestrator", journal, lambda: "failed")
    factory.assert_not_called()


def test_human_stopped_finalized_pilot_is_complete():
    """Проверяет завершение пилота после операторской остановки и финализации."""
    factory = Mock()
    journal = Mock()
    journal.status.return_value = {**status(2, True), "stopped": True}
    assert run_role(factory, "start", "orchestrator", journal)["completed"]
    factory.assert_not_called()


@pytest.mark.parametrize(('version', 'limit'), [('ar12-f1-latency-v2', 5),
                                             ('ar12-f1-latency-v4', 5), ('ar12-f1-latency-v5', 3)])
def test_latency_metric_prompt_uses_exact_formula_and_diagnostic_throughput(tmp_path, version, limit):
    import json
    campaign = tmp_path / 'campaign'
    (campaign / 'metric').mkdir(parents=True)
    (campaign / 'runtime.json').write_text('{}')
    (campaign / 'campaign.md').write_text('New latency-aware campaign')
    (campaign / 'metric/metric.json').write_text(json.dumps({
        'version': version, 'aggregation': {'argv': ['python', 'score.py', '1000']},
    }))
    prompt = prompt_for('researcher', campaign, 'candidate', train_url='http://train.example.invalid')
    assert f'score = F1 * exp(-max(p99_ms - {limit}, 0))' in prompt
    assert 'Throughput is diagnostic only and never changes score or candidate eligibility.' in prompt
    assert 'p99_ms, latency_penalty and throughput' in prompt
    if version == 'ar12-f1-latency-v2':
        assert '500 synthetic messages' in prompt
        assert '75 to 172 characters' in prompt
    else:
        assert '5 synthetic warmup calls and 100 measured calls' in prompt
        assert 'train benchmark and quality share one container' in prompt
    assert '100 synthetic messages' not in prompt


def test_finalizer_starts_only_after_public_rounds_finish():
    rounds = Mock()
    rounds.run.return_value = [{'candidate_id': 'variant-1',
                                'public': {'status': 'complete', 'score': 0.42}}]
    agent = Mock()
    agent.run_conversation.return_value = {'completed': True, 'final_response': 'finalized'}
    journal = Mock()
    journal.status.side_effect = [status(2), status(0), status(0, True)]

    def factory():
        rounds.run.assert_called_once()
        return agent

    run_role(factory, 'conditions', 'orchestrator', journal, rounds=rounds)
    prompt = agent.run_conversation.call_args.args[0]
    assert '0.42' in prompt
    assert 'Do not propose hypotheses' in prompt


def test_finalizer_cannot_bypass_incomplete_rounds():
    rounds, factory, journal = Mock(), Mock(), Mock()
    rounds.run.return_value = []
    journal.status.return_value = status(2)
    with pytest.raises(RuntimeError, match='finalization is forbidden'):
        run_role(factory, 'conditions', 'orchestrator', journal, rounds=rounds)
    factory.assert_not_called()


def test_finalized_search_with_pending_private_submission_never_restarts_rounds():
    rounds, agent, journal = Mock(), Mock(), Mock()
    journal.status.return_value = status(0, True)
    agent.run_conversation.return_value = {'completed': True, 'final_response': 'submitted'}
    read_private = Mock(side_effect=[None, 'complete'])
    run_role(lambda: agent, 'conditions', 'orchestrator', journal, read_private, rounds=rounds)
    rounds.run.assert_not_called()
    assert 'already finalized' in agent.run_conversation.call_args.args[0]


def test_cached_finalizer_turns_do_not_trigger_the_no_progress_guard():
    agent, journal = Mock(), Mock()
    count = 0

    def run(*args, **kwargs):
        nonlocal count
        count += 1
        agent._ar12_checkpoint_replayed = count <= 3
        return {'completed': True, 'messages': [{'role': 'assistant', 'content': 'saved'}]}

    agent.run_conversation.side_effect = run
    journal.status.side_effect = [status(0)] * 4 + [status(0, True)]
    assert run_role(lambda: agent, 'finalize', 'orchestrator', journal)['completed']
    assert count == 4
