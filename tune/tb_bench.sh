#!/bin/bash
# tb_bench.sh - toolbelt agent task on each model config: launch (ministrata), run tune/tb_agent.py per thinking level, stop.
ROOT="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"   # the ministrata checkout
cd "$ROOT"
run_cfg() {   # config label [thinking...]
  cfg=$1; shift
  ministrata "$cfg" --host 127.0.0.1 > tune/logs/tb-$cfg.server.log 2>&1 & SP=$!
  for i in $(seq 1 150); do sleep 4; curl -s -m 2 http://127.0.0.1:8080/v1/models >/dev/null && break; kill -0 $SP 2>/dev/null || break; done
  for th in "$@"; do
    lab="$cfg-$th"; arg=(); [ "$th" != auto ] && arg=(--thinking "$th")
    timeout 1500 ~/toolbelt/.venv/bin/python tune/tb_agent.py "$lab" "${arg[@]}" 2>&1 | grep -E "^\[|tool |^---- workspace" | cut -c1-200
  done
  kill $SP; wait $SP 2>/dev/null
  for i in $(seq 1 60); do pgrep -f "build-q4lite/strata --serve" >/dev/null || break; sleep 2; done; sleep 5
}
run_cfg swift-64k auto low
echo "=== ALL DONE $(date +%T)"
