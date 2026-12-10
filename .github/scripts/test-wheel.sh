#!/bin/sh
set -eu

python -m pip install --only-binary=:all: pytest "$@"
for pillow in 10.3.0 10.4.0 11.0.0 11.1.0 11.2.1 11.3.0 12.0.0 12.1.1 12.2.0 12.3.0 13.0.0; do
    python -m pip install --only-binary=:all: "Pillow==$pillow"
    python -m pytest -q -p no:cacheprovider python/tests
done
