#!/usr/bin/env bash
# Build the docs site: Mr.Docs API reference first, then the ProperDocs site into site/.
# Override the generator with MRDOCS=/path/to/mrdocs.
set -euo pipefail
cd "$(dirname "$0")/.."

"${MRDOCS:-mrdocs}" --config=docs/mrdocs.yml
properdocs build
