"""Adapt trusted upstream factories in a private namespace without modifying Arena files or globals."""

import inspect
import linecache
from collections.abc import Callable, Sequence
from types import FunctionType


def adapt_factory(factory: Callable, changes: Sequence[tuple[str, str]], *,
                  module: str, bindings: dict) -> Callable:
    """Keep the upstream HTTP, isolation and resource logic; replace only explicit diagnostics hooks.

    Arena exposes a scalar aggregator without a report callback. Compiling its factory in a
    separate namespace avoids a full service fork and process-global monkey patches. Every
    expected hook must occur exactly once, so an incompatible upstream change fails at startup.
    """
    source = inspect.getsource(factory)
    for before, after in changes:
        if source.count(before) != 1:
            raise RuntimeError(f'Unsupported Arena factory {factory.__module__}.{factory.__name__}: '
                               f'expected exactly one diagnostics hook {before!r}')
        source = source.replace(before, after, 1)
    if not isinstance(factory, FunctionType):
        raise TypeError('Expected a Python factory')
    namespace = {**factory.__globals__, **bindings, '__name__': module}
    filename = f'<{module}:Arena.{factory.__name__}>'
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    # Both the source and changes are trusted framework code, never candidate input.
    exec(compile(source, filename, 'exec'), namespace)  # noqa: S102 -- isolated trusted factory adaptation.
    return namespace[factory.__name__]
