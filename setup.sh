#!/bin/bash
# One-time setup, inside a Python 3.10 environment: the pinned packages and the OGBench reference code at the commit every result used.
set -e; cd "$(dirname "$0")"
pip install -r requirements.txt
if [ ! -d ext/ogbench/impls ]; then git clone -q https://github.com/seohongpark/ogbench.git ext/ogbench; fi
git -C ext/ogbench checkout -q 6eda27402c69681cfe584cc9f3a3fe2a24ec9163
python ogfleet.py check
