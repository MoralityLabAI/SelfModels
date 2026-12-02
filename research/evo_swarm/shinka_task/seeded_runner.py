"""Seed the upstream proposal-template and island samplers before invoking its CLI."""
import random

import numpy as np

random.seed(17)
np.random.seed(17)

from shinka.cli.run import main

if __name__ == "__main__":
    raise SystemExit(main())
