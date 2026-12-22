# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Preview per-rank work and memory without starting any simulator."""

import argparse
import json
from dataclasses import asdict

from . import load_plan

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("plan")
args = parser.parse_args()
print(json.dumps([asdict(rank) for rank in load_plan(args.plan)], indent=2))  # noqa: T201
