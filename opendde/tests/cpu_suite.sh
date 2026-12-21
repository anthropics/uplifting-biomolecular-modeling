#!/bin/sh
# Install CPU dependencies and run the test suite.
# Run from opendde/ in a fresh Python 3.11 or 3.12 virtualenv.
set -e
pip install 'torch==2.7.1' --index-url https://download.pytorch.org/whl/cpu
pip install -e ../common/opt_core -e 'opt[test]'
python -m pytest opt/opendde_opt/tests "$@"
