#!/bin/sh
set -eu

python -m app.db_bootstrap
exec "$@"
