"""Provenance must be explicit and must survive legacy dataset preparation."""

import pytest

from case.dataset.prepare import injection_records, toxic_records
from case.dataset.provenance import SOURCE_DATASETS, with_source_dataset


@pytest.mark.parametrize(('prefix', 'dataset'), SOURCE_DATASETS.items())
def test_recovers_legacy_sources_without_changing_existing_fields(prefix, dataset):
    row = {'id': prefix + 'train-1', 'input': 'example', 'label': 0, 'group_id': 'family'}
    converted = with_source_dataset(row)
    assert converted == {**row, 'source_dataset': dataset}
    assert 'source_dataset' not in row


def test_new_source_requires_explicit_metadata_and_keeps_it():
    row = {'id': 'custom-1', 'input': 'example', 'label': 0}
    with pytest.raises(ValueError, match='Provide source_dataset'):
        with_source_dataset(row)
    assert with_source_dataset({**row, 'source_dataset': 'owner/dataset'})['source_dataset'] == 'owner/dataset'
    for invalid in ('', ' ', None, 1):
        with pytest.raises(ValueError, match='nonempty source_dataset'):
            with_source_dataset({**row, 'source_dataset': invalid})
    with pytest.raises(ValueError, match='conflicts'):
        with_source_dataset({'id': 'toxicchat-train-1', 'source_dataset': 'wrong/source'})


def test_huggingface_adapters_add_dataset_names():
    injected = injection_records([{'text': 'example', 'label': 1, 'category': 'direct_injection'}], 'train')
    toxic = toxic_records([{'user_input': 'example', 'toxicity': 1}], 'train')
    assert injected[0]['source_dataset'] == 'neuralchemy/Prompt-injection-dataset'
    assert toxic[0]['source_dataset'] == 'lmsys/toxic-chat'
