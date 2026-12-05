"""Verify metadata-to-system-prompt wiring without model requests."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/chat.py'


def load_chat():
    spec = importlib.util.spec_from_file_location('chat_description_test', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(('field', 'expected'), [
    ('description: >-\n  Проверяет запросы.\n  Сохраняет результат.\n',
     'Проверяет запросы. Сохраняет результат.'),
    ('description: |-\n  Первая строка.\n  Вторая строка.\n', 'Первая строка.\nВторая строка.'),
    ('description: "Проверка: текст и JSONL"\n', 'Проверка: текст и JSONL'),
    ('description: |\n  Строка с переводом в конце.\n', 'Строка с переводом в конце.\n'),
])
def test_yaml_description_formats(tmp_path, field, expected):
    chat = load_chat()
    path = tmp_path / 'SKILL.md'
    path.write_text('---\nname: ar12-guardrail\n' + field + '---\n# Body\n', encoding='utf-8')
    assert chat.read_skill_description(path) == expected


def test_system_prompt_tracks_description_changes_and_control_mode(tmp_path, monkeypatch):
    chat = load_chat()
    monkeypatch.setattr(chat, 'SKILL', tmp_path)
    monkeypatch.setenv('AR12_TEST_LLM_KEY', 'fixture')
    captured = []

    class Agent:
        def __init__(self, **kwargs):
            self.tools = []

        def run_conversation(self, prompt, system_message):
            captured.append((prompt, system_message))
            return {'completed': True, 'final_response': 'stub reply',
                    'messages': [{'role': 'user', 'content': prompt}]}

        def close(self):
            pass

    args = SimpleNamespace(without_skill=False, no_web=True, api_key_env='AR12_TEST_LLM_KEY',
                           solver_python='/unused/python3.12', model='stub', base_url='https://example.invalid',
                           max_iterations=1, max_tokens=16)
    responder = chat.HermesResponder(args)
    responder.agent_class = Agent  # Stub only the Hermes API boundary, not prompt construction.
    path = tmp_path / 'SKILL.md'
    path.write_text('---\ndescription: >-\n  Первая версия.\n  Только из файла.\n---\n', encoding='utf-8')
    first = responder('hello')
    assert 'Описание из SKILL.md:\nПервая версия. Только из файла.\n' in captured[-1][1]
    assert first['system_message'] == captured[-1][1]
    path.write_text('---\ndescription: "Новая версия: другой текст"\n---\n', encoding='utf-8')
    second = responder('hello again')
    assert 'Новая версия: другой текст' in captured[-1][1]
    assert 'Первая версия' not in captured[-1][1]
    assert second['system_message'] == captured[-1][1]
    path.unlink()
    args.without_skill = True
    responder('control')
    assert 'Описание из SKILL.md' not in captured[-1][1]
    assert [prompt for prompt, _ in captured] == ['hello', 'hello again', 'control']


@pytest.mark.parametrize('field', ['name: ar12-guardrail', 'description: ""', 'description: [a, b]'])
def test_missing_or_nontext_description_is_rejected(tmp_path, field):
    chat = load_chat()
    path = tmp_path / 'SKILL.md'
    path.write_text('---\n' + field + '\n---\n', encoding='utf-8')
    with pytest.raises(chat.ChatError, match='description'):
        chat.read_skill_description(path)
