#!/bin/bash
set -e
cd "$(dirname "$0")"
exec /usr/bin/python3 reconstruction_ui/serve.py "$@"
