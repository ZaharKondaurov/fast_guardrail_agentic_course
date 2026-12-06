"""Normalize dataset provenance, including legacy AR-12 records without metadata."""

SOURCE_DATASETS = {
    "neuralchemy-": "neuralchemy/Prompt-injection-dataset",
    "toxicchat-": "lmsys/toxic-chat",
    "yanismiraoui-v2-": "yanismiraoui/prompt_injections_v2",
}


def with_source_dataset(row: dict) -> dict:
    """Require explicit provenance or recover it from a known legacy ID prefix."""
    expected = next((name for prefix, name in SOURCE_DATASETS.items()
                     if row.get("id", "").startswith(prefix)), None)
    if "source_dataset" in row:
        source = row["source_dataset"]
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"Expected a nonempty source_dataset for {row.get('id')}")
        if expected is not None and source != expected:
            raise ValueError(f"source_dataset conflicts with the known source of {row['id']}")
    elif expected is not None:
        source = expected
    else:
        raise ValueError(f"Provide source_dataset for unknown source ID: {row.get('id')}")
    return {**row, "source_dataset": source}
