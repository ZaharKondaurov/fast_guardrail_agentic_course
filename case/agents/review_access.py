"""Read-only reviewer tools, enforced both in model schemas and at dispatch."""

import json

READ_TOOLS = {'read_file', 'search_files'}


def restrict_review(agent):
    original = agent._execute_tool_calls
    schemas = getattr(agent, 'tools', None)
    if not isinstance(schemas, list):
        raise TypeError('Reviewer runtime must expose its tool schemas')
    selected = [tool for tool in schemas if tool.get('function', {}).get('name') in READ_TOOLS]
    if {tool['function']['name'] for tool in selected} != READ_TOOLS:
        raise RuntimeError('Reviewer runtime must provide read_file and search_files')
    agent.tools = selected
    agent.valid_tool_names = set(READ_TOOLS)
    # Never reinterpret a forbidden write/execute request as a similarly named
    # read tool before the dispatch guard sees it.
    agent._repair_tool_call = lambda *args, **kwargs: None

    def execute(assistant_message, messages, *args, **kwargs):
        if any(call.function.name not in READ_TOOLS for call in assistant_message.tool_calls):
            for call in assistant_message.tool_calls:
                messages.append({'role': 'tool', 'tool_call_id': call.id, 'content': json.dumps({
                    'error': 'Review is read-only: use read_file or search_files. '
                             'Do not execute code or write files; the controller saves your review.',
                })})
            return None
        return original(assistant_message, messages, *args, **kwargs)

    agent._execute_tool_calls = execute
    agent._ar12_read_only_review = True
