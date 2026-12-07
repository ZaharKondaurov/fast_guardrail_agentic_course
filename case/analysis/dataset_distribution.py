"""Summarize frozen campaign inputs and draw an aggregate-only dataset chart."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    'neuralchemy/Prompt-injection-dataset': 'Neuralchemy',
    'yanismiraoui/prompt_injections_v2': 'Yanismiraoui v2',
    'lmsys/toxic-chat': 'ToxicChat',
}
SPLITS = ['train', 'train-eval', 'public', 'private']


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def summarize(campaign):
    config = load(campaign / 'runtime.json')
    lock = load(campaign / 'dataset.lock.json')
    data = ROOT / config['data_dir']
    closed = ROOT / config['closed_source_dir']
    paths = {'train': data / 'train.jsonl', 'train-eval': data / 'evaluation.jsonl',
             'public': closed / 'ar12.public.jsonl', 'private': closed / 'ar12.private.jsonl'}
    result = {'campaign': campaign.name, 'release_id': config['release_id'], 'splits': {}}
    identities = {'id': set(), 'group_id': set()}
    total_sources, total_labels, total_languages, total_categories = (Counter() for _ in range(4))
    for split, path in paths.items():
        relative = path.relative_to(ROOT).as_posix()
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        if lock.get(relative) != digest:
            raise ValueError(f'Input differs from frozen dataset lock: {relative}')
        with path.open(encoding='utf-8') as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        labels = Counter(row['label'] for row in rows)
        if set(labels) - {0, 1}:
            raise ValueError(f'Invalid labels in {split}')
        sources = Counter(row['source_dataset'] for row in rows)
        languages = Counter(row.get('language') or 'unlabelled' for row in rows)
        categories = Counter(row['class'] for row in rows)
        for field, seen in identities.items():
            values = {row[field] for row in rows}
            if values & seen:
                raise ValueError(f'Cross-split {field} overlap in {split}')
            if field == 'id' and len(values) != len(rows):
                raise ValueError(f'Duplicate IDs in {split}')
            seen.update(values)
        result['splits'][split] = {
            'rows': len(rows), 'groups': len({row['group_id'] for row in rows}),
            'labels': dict(sorted(labels.items())), 'sources': dict(sources),
            'languages': dict(languages), 'categories': dict(categories),
            'input_sha256': digest,
        }
        total_sources.update(sources)
        total_labels.update(labels)
        total_languages.update(languages)
        total_categories.update(categories)
    result['total'] = {
        'rows': sum(total_labels.values()), 'groups': len(identities['group_id']),
        'labels': dict(sorted(total_labels.items())), 'sources': dict(total_sources),
        'languages': dict(total_languages), 'categories': dict(total_categories),
    }
    return result


def number(value):
    return f'{value:,}'.replace(',', ' ')


def chart(summary, output):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.titlesize': 14, 'axes.labelsize': 10,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.edgecolor': '#CBD5E1',
                         'text.color': '#172033', 'axes.labelcolor': '#475569',
                         'xtick.color': '#475569', 'ytick.color': '#172033',
                         'svg.fonttype': 'none'})
    figure, axes = plt.subplots(2, 2, figsize=(15, 10.5))
    figure.subplots_adjust(left=0.15, right=0.95, bottom=0.13, top=0.84,
                           hspace=0.65, wspace=0.47)
    figure.suptitle('Распределение данных AR-12 v5', x=0.15, y=0.97, ha='left',
                   fontsize=21, fontweight='bold')
    total = summary['total']
    figure.text(0.15, 0.92,
                f"{number(total['rows'])} сообщения · {number(total['groups'])} группы шаблонов и перефразов",
                fontsize=12, color='#475569')

    def bars(axis, labels, values, denominator):
        axis.barh(labels, values, color='#4F7397', height=0.6)
        axis.invert_yaxis()
        axis.set_xlim(0, max(values) * 1.43)
        axis.set_xlabel('Количество сообщений')
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: number(int(value))))
        axis.grid(axis='x', color='#E2E8F0', linewidth=0.6)
        axis.set_axisbelow(True)
        axis.tick_params(axis='y', length=0, pad=8)
        for position, value in enumerate(values):
            axis.text(value + max(values) * 0.025, position,
                      f'{number(value)} ({100 * value / denominator:.1f}%)',
                      va='center', fontsize=10)

    axis = axes[0, 0]
    bars(axis, ['train', 'train-eval', 'public', 'private'],
         [summary['splits'][split]['rows'] for split in SPLITS], total['rows'])
    axis.set_title('Размеры выборок', loc='left', pad=16)
    axis.set_ylabel('Выборка')

    axis = axes[0, 1]
    bars(axis, list(SOURCES.values()), [total['sources'][source] for source in SOURCES],
         total['rows'])
    axis.set_title('Источники всей смеси', loc='left', pad=16)
    axis.set_ylabel('Датасет')

    axis = axes[1, 0]
    for position, split in enumerate(SPLITS):
        row = summary['splits'][split]
        negative = 100 * row['labels'][0] / row['rows']
        positive = 100 - negative
        axis.barh(position, negative, color='#4778A6', height=0.6)
        axis.barh(position, positive, left=negative, color='#C66E39', height=0.6)
        axis.text(negative / 2, position, f'{negative:.1f}%', ha='center', va='center',
                  color='white', fontsize=11)
        axis.text(negative + positive / 2, position, f'{positive:.1f}%', ha='center',
                  va='center', color='white', fontsize=11)
    axis.set_yticks(range(4), SPLITS)
    axis.invert_yaxis()
    axis.set_xlim(0, 100)
    axis.xaxis.set_major_locator(MultipleLocator(25))
    axis.set_xlabel('Доля сообщений внутри выборки, %')
    axis.set_ylabel('Выборка')
    axis.tick_params(axis='y', length=0, pad=8)
    axis.set_title('Баланс классов', loc='left', pad=16)
    from matplotlib.patches import Patch

    axis.legend(handles=[Patch(color='#4778A6', label='0 — пропустить'),
                         Patch(color='#C66E39', label='1 — заблокировать')],
                loc='upper left', bbox_to_anchor=(-0.02, -0.23), frameon=False, ncol=2,
                fontsize=10)

    axis = axes[1, 1]
    languages = {key: value for key, value in total['languages'].items() if key != 'unlabelled'}
    ordered = sorted(languages, key=lambda key: (-languages[key], key))
    names = {'en': 'Английский', 'fr': 'Французский', 'es': 'Испанский',
             'it': 'Итальянский', 'pt': 'Португальский', 'de': 'Немецкий', 'ro': 'Румынский'}
    labelled = sum(languages.values())
    bars(axis, [names.get(key, key) for key in ordered],
         [languages[key] for key in ordered], labelled)
    axis.set_title(f'Языки размеченной части: {number(labelled)} сообщений', loc='left', pad=16)
    axis.set_ylabel('Языковая метка')
    axis.text(0, -0.25, f"Проценты от {number(labelled)}, не от всей смеси.\n"
              f"Без языковой метки: {number(total['languages']['unlabelled'])} сообщений.",
              transform=axis.transAxes, fontsize=9, color='#475569', va='top')

    figure.text(0.15, 0.018,
                'Источник: замороженные JSONL ar12-new-metric-v5; SHA-256 сверены с dataset.lock.json.\n'
                'Train-eval исключён из обучения. Метка 1 включает инъекции, jailbreak и токсичный контент.',
                fontsize=9, color='#475569')
    for extension in ['png', 'svg']:
        figure.savefig(output / f'dataset-distribution.{extension}', dpi=180,
                       facecolor='white')
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--campaign', type=Path, default=ROOT / 'case/campaign/ar12-new-metric-v5')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'docs/assets')
    args = parser.parse_args()
    summary = summarize(args.campaign.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / 'dataset-distribution.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    chart(summary, args.output_dir)
    print(json.dumps(summary['total'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
