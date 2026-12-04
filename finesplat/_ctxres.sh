#!/usr/bin/env bash
set -o pipefail
F="${1:-/tmp/ctx15k.log}"
grep -a "PSNR mean" "$F" | tail -6
echo "--- 边际"
grep -a "ctx" "$F" | grep -a "dB" | tail -6
