"""Read-only reviews must not depend on obeying a natural-language instruction."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from case.agents.review_access import READ_TOOLS, restrict_review


def agent():
    return SimpleNamespace(tools=[{'type': 'function', 'function': {'name': name}}
                                 for name in ['read_file', 'search_files', 'write_file', 'patch', 'terminal']],
                           _execute_tool_calls=Mock(return_value='read result'))


def calls(*names):
    return SimpleNamespace(tool_calls=[SimpleNamespace(id=f'call-{i}', function=SimpleNamespace(name=name))
                                       for i, name in enumerate(names)])


@pytest.mark.parametrize('forbidden', ['terminal', 'write_file', 'patch', 'execute_code', 'process',
                                       'seeded_python_other', 'delegate_task', 'tool_search'])
def test_reviewer_cannot_execute_or_write_even_with_hallucinated_tool_names(forbidden):
    reviewer = agent()
    original = reviewer._execute_tool_calls
    restrict_review(reviewer)
    assert {schema['function']['name'] for schema in reviewer.tools} == READ_TOOLS
    assert reviewer.valid_tool_names == READ_TOOLS
    assert reviewer._repair_tool_call(forbidden) is None
    messages = []
    reviewer._execute_tool_calls(calls('read_file', forbidden), messages, 'task')
    original.assert_not_called()
    assert len(messages) == 2
    assert all('read-only' in json.loads(row['content'])['error'] for row in messages)


def test_reading_and_searching_are_available_without_mutating_other_agents():
    reviewer, other = agent(), agent()
    original = reviewer._execute_tool_calls
    restrict_review(reviewer)
    batch, messages = calls('read_file', 'search_files'), []
    assert reviewer._execute_tool_calls(batch, messages, 'task') == 'read result'
    original.assert_called_once_with(batch, messages, 'task')
    assert len(other.tools) == 5


def test_unknown_runtime_cannot_silently_leave_a_reviewer_unrestricted():
    reviewer = agent()
    reviewer.tools = []
    with pytest.raises(RuntimeError, match='read_file and search_files'):
        restrict_review(reviewer)
