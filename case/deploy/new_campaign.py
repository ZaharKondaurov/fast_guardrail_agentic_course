"""Create a fresh campaign configuration from pinned inputs, without copying run artifacts."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluator.metric_package import metric_package_provenance

ROOT = Path(__file__).resolve().parents[2]


def create_campaign(template: Path, campaign: Path) -> Path:
    template = template.resolve(strict=True)
    campaign = campaign.absolute()
    if campaign.parent.resolve(strict=True) != ROOT / 'case/campaign':
        raise ValueError('Create the campaign directly inside case/campaign')
    if campaign.exists() or campaign.is_symlink():
        raise FileExistsError(f'Campaign already exists: {campaign}; choose a new name')
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_-]*', campaign.name):
        raise ValueError('Campaign name must contain only letters, digits, underscores and hyphens')
    config = json.loads((template / 'runtime.json').read_text())
    lock = json.loads((template / 'dataset.lock.json').read_text())
    sources = [f'{config["closed_source_dir"]}/ar12.{split}.jsonl' for split in ('train', 'public', 'private')]
    sources.extend([f'{config["closed_source_dir"]}/report.json', config['evaluation_ids']])
    for source in sources:
        with (ROOT / source).open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != lock[source]:
            raise ValueError(f'Template input changed: {source}; restore the pinned data')
    metric_package_provenance(template / 'metric')
    relative = campaign.relative_to(ROOT).as_posix()
    release = f'{campaign.name}-seed{config.get("seed", 42)}-v1'
    if release in {config['release_id'], config['conditions_id']}:
        raise ValueError('The new campaign must have its own release and conditions')
    config.update(data_dir=f'{relative}/.run/data', evaluation_ids=f'{relative}/evaluation-ids.txt',
                  conditions_id=release, release_id=release)
    # Explicit allowlist: never copy .run, exports, weights, journal, tokens or profiles.
    with TemporaryDirectory(prefix='.new-campaign-', dir=campaign.parent) as directory:
        staged = Path(directory) / 'config'
        staged.mkdir()
        for name in ('campaign.md', 'launch.md', 'preparation.md'):
            text = (template / name).read_text(encoding='utf-8').replace(template.name, campaign.name)
            (staged / name).write_text(text, encoding='utf-8')
        for name in ('evaluation-ids.txt', 'evaluation-selection.json'):
            shutil.copyfile(template / name, staged / name)
        metric_lock = json.loads((template / 'metric/metric.lock.json').read_text())
        (staged / 'metric').mkdir()
        for name in [*metric_lock['files'], 'metric.lock.json']:
            shutil.copyfile(template / 'metric' / name, staged / 'metric' / name)
        (staged / 'runtime.json').write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
        staged.rename(campaign)
    return campaign


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--template', type=Path, default=Path('case/campaign/ar12-new-metric-v5'))
    parser.add_argument('--campaign', type=Path, required=True)
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error('Run this command from the repository root')
    try:
        result = create_campaign(args.template, args.campaign)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'{error}\n')
    print(f'Created configuration: {result.relative_to(ROOT)}')
    print('Next: freeze_campaign, e2e.sh prepare, setup, evaluators, run; see README.md')


if __name__ == '__main__':
    main()
