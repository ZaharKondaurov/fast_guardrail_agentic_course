"""Apply the controller's task seed to ordinary Python training descendants."""

import os
import sys
import traceback

if os.environ.get('AR12_SEEDED_EXECUTION') == '1':
    try:
        from case.agents.seed_support import (
            campaign_seed,
            seed_children,
            seed_libraries,
        )

        seed = campaign_seed({'seed': int(os.environ['AR12_SEED'])})
        seed_libraries(seed, independent_defaults=True)
        seed_children(seed)
    except BaseException:  # noqa: BLE001 -- Python otherwise continues after a failed sitecustomize import.
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        os._exit(78)
