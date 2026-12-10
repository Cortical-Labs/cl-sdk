#!/bin/bash
set -o errexit
set -o nounset
cd "$(dirname "$0")"

source python.sh

REPO_ROOT=$(git rev-parse --show-toplevel 2>/dev/null || pwd -P)
NOTICE_MATERIALIZER="$REPO_ROOT/hw/plconfig/materialize_oss_notices.py"
NOTICE_LOCK="$REPO_ROOT/hw/plconfig/oss-notices.lock.json"

if [ -f "$NOTICE_MATERIALIZER" ] && [ -f "$NOTICE_LOCK" ]; then
    "$PYTHON" "$NOTICE_MATERIALIZER" \
        --repo-root "$REPO_ROOT" \
        --lock "$NOTICE_LOCK"
elif [ ! -f THIRD_PARTY_NOTICES.md ] \
    || [ ! -f LICENSES/three.js/LICENSE ] \
    || [ ! -f LICENSES/msgpack-lite-numpy/LICENSES.txt ]; then
    >&2 echo "Generated third-party notices are missing." \
        "Run 'make update-oss-notices' in cl-system before copying cl-sdk."
    exit 1
fi

echo "Deactivating any active virtual environment..."
deactivate 2>/dev/null || true

# Create and activate a clean build venv
rm -rf .venv-build dist
"$PYTHON" -m venv .venv-build
source .venv-build/bin/activate
python -m pip install --upgrade pip
python -m pip install --upgrade build

# And build. This recreates dist/*
rm -rf dist
python -m build
deactivate

# Done. List the files in the tarball.
echo -e "\033[1mCreated:\033[0m"
find dist -mindepth 1 | sed 's/^/    /'

echo -e "\033[1mTarball contents:\033[0m"
tar tzf dist/*.tar.gz | sed 's/^/    /'

echo -e "\033[1mWheel contents:\033[0m"
unzip -Z1 dist/*.whl | sed 's/^/    /'

echo
echo "Done. You'll need to reactivate your previous virtual environment if you had one."
