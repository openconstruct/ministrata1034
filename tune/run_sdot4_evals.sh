#!/bin/bash
# run_sdot4_evals.sh - quality evals of build-tune/strata-poly.sdot4 for the 4 PolyStrata configs (temp *-sdot4eval.json configs)
cd /home/jerr/mellum1034/terminal
for c in strata-mellum-instruct strata-mellum-think strata-minicpm5 strata-minicpm5-nothink; do
  echo "=== $c $(date +%T)"
  .venv/bin/python serve/server.py --engine strata --config $c-sdot4eval.json --port 8080 --host 127.0.0.1 > ../tune/logs/$c-sdot4eval.server.log 2>&1 &
  SP=$!
  for i in $(seq 1 120); do sleep 5; curl -s -m 2 http://127.0.0.1:8080/v1/models >/dev/null && break; done
  .venv/bin/python ../tune/eval_server.py ${c#strata-}-sdot4 2>&1 | tee ../tune/eval-${c#strata-}-sdot4.log | grep "^=="
  kill $SP; wait $SP 2>/dev/null
  for i in $(seq 1 30); do pgrep -f "build-tune/strata-poly.sdot4 --serve" >/dev/null || break; sleep 2; done
done
echo "=== ALL DONE $(date +%T)"
