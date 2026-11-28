#!/bin/bash
# usage: loop/capped.sh <GB> <cmd...>  -> runs cmd in its own cgroup with a hard RAM cap and no swap; over the cap only this job is killed.
GB=$1; shift; exec systemd-run --user --scope --quiet -p MemoryMax=${GB}G -p MemorySwapMax=0 "$@"
