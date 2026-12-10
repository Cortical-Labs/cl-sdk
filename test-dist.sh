#!/bin/bash
set -o errexit
set -o nounset
cd "$(dirname "$0")"

source python.sh

echo "Deactivating any active virtual environment..."
deactivate 2>/dev/null || true

rm -f dist/.tested
wheels=(dist/*.whl)
if [[ ${#wheels[@]} -ne 1 || ! -f "${wheels[0]}" ]]
then
    >&2 echo "Expected exactly one dist/*.whl. Please run build.sh first."
    exit 1
fi

# Create and activate a clean test venv
rm -rf .venv-test
"$PYTHON" -m venv .venv-test
source .venv-test/bin/activate
python -m pip install --upgrade pip
python -m pip install --upgrade "${wheels[0]}[test]"

# And test.
echo -e "\033[1mTesting:\033[0m"
python -m pytest -v
touch dist/.tested

echo
echo "Done. You'll need to reactivate your previous virtual environment if you had one."
