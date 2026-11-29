"""Keep local operator benchmarks out of staged agent workspaces."""

from case.deploy.agents import copy_tree


def test_operator_results_are_not_copied_with_baseline_sources(tmp_path):
    """Не передаёт private-отчёты из .results агентам при копировании исходников бейзлайнов."""
    source = tmp_path / 'baseline'
    (source / '.results/run/workspace').mkdir(parents=True)
    (source / '.results/run/private.json').write_text('{"score": 0.9}')
    (source / '.results/run/workspace/report.md').write_text('Operator private report')
    (source / 'solve.py').write_text('print(0)')
    destination = tmp_path / 'agent'
    copy_tree(source, destination)
    assert (destination / 'solve.py').read_text() == 'print(0)'
    assert not (destination / '.results').exists()
