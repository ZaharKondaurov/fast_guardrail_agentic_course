"""Publish complete immutable package copies; preserve damaged old copies for inspection."""

import shutil

from evaluator.client import ClientError, pack_candidate


def quarantine(path):
    index = 1
    while path.with_name(f'{path.name}-interrupted-{index}').exists():
        index += 1
    destination = path.with_name(f'{path.name}-interrupted-{index}')
    path.rename(destination)
    return destination


def materialize(target, identifier, expected_digest, populate):
    damaged = False
    if target.is_symlink():
        raise ValueError('Snapshot copies must not be symlinks')
    if target.exists():
        try:
            if pack_candidate(identifier, target).digest() == expected_digest:
                return damaged
        except ClientError:
            pass
        quarantine(target)
        damaged = True
    staging = target.with_name(f'.{target.name}.restoring')
    if staging.is_symlink():
        raise ValueError('Snapshot staging must not be a symlink')
    if staging.exists():
        shutil.rmtree(staging)
    populate(staging)
    if pack_candidate(identifier, staging).digest() != expected_digest:
        raise ValueError('Restored package differs from its immutable source')
    staging.rename(target)
    return damaged
