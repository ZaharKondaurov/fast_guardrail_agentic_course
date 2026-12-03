"""Bound consecutive unfinished model requests, independently of Hermes retry branches."""

from contextvars import ContextVar

MAX_REASONING_REQUESTS = 3
active_recovery: ContextVar['ReasoningRecovery | None'] = ContextVar('ar12_reasoning_recovery', default=None)


class ReasoningRecovery:
    def __init__(self, state=None, *, save=None):
        self.state = dict(state) if state is not None else {'max_requests': 0, 'none_requests': 0}
        if (set(self.state) != {'max_requests', 'none_requests'}
                or any(type(value) is not int for value in self.state.values())
                or not 0 <= self.state['max_requests'] <= MAX_REASONING_REQUESTS
                or not 0 <= self.state['none_requests'] <= 1
                or self.state['none_requests'] and self.state['max_requests'] != MAX_REASONING_REQUESTS):
            raise ValueError('Invalid reasoning recovery checkpoint')
        self.save = save

    def _save(self):
        if self.save is not None:
            self.save(dict(self.state))

    def prepare(self, request):
        """Reserve an attempt durably before sending, including requests interrupted in flight."""
        if self.state['none_requests']:
            raise RuntimeError('No complete model answer after 3 reasoning=max requests and 1 reasoning=none request; '
                               'the assignment remains unfinished')
        if self.state['max_requests'] < MAX_REASONING_REQUESTS:
            effort = 'max'
            self.state['max_requests'] += 1
        else:
            effort = 'none'
            self.state['none_requests'] += 1
        self._save()
        return request | {'reasoning_effort': effort}

    def observe(self, response):
        """Only a complete visible reply/tool call starts a new allowance."""
        choices = getattr(response, 'choices', None)
        if not choices:
            return
        choice = choices[0]
        message = choice.message
        content = getattr(message, 'content', None)
        visible = isinstance(content, str) and bool(content.strip())
        if choice.finish_reason in {'stop', 'tool_calls', 'function_call'} and (
                visible or getattr(message, 'tool_calls', None) or getattr(message, 'function_call', None)):
            self.state.update(max_requests=0, none_requests=0)
            self._save()
