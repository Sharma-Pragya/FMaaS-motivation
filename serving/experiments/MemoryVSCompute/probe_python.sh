#!/bin/bash
# MemoryVSCompute/probe_python.sh — the runner's $PYTHON for search.py probes.
#
# The RTVSntask runner runs every Python step as `$PYTHON ...` and lets PYTHON
# be overridden. search.py points it here for short probes only. This script
# runs the real interpreter (MVC_REAL_PYTHON) with the same arguments, except
# that the runner's client, experiments/RTVSntask/<set>/run.py, is replaced by
# probe_client.py (which loads that same file and adds the early abort). Device
# servers and every other call are passed through untouched.
set -euo pipefail

: "${MVC_REAL_PYTHON:?MVC_REAL_PYTHON must name the real interpreter}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

args=("$@")
for i in "${!args[@]}"; do
    case "${args[$i]}" in
        */RTVSntask/*/run.py)
            export MVC_WRAPPED_RUNPY="${args[$i]}"
            args[$i]="${HERE}/probe_client.py"
            break ;;
    esac
done

# MVC_REAL_PYTHON may be a command with arguments (conda run ... python), so it
# is word-split on purpose.
# shellcheck disable=SC2086
exec $MVC_REAL_PYTHON "${args[@]}"
