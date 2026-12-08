#!/bin/bash
# run_final_evals.sh - quality evals of the final candidate configs (rocBLAS table all; Qwen4 + few-row experts + MTP drafter)
cd /home/jerr/mellum1034/terminal
for c in strata-qwen4-nothink strata-qwen4 strata-mellum-instruct strata-mellum-think strata-minicpm5 strata-minicpm5-nothink; do
  echo "=== $c $(date +%T)"
  .venv/bin/python serve/server.py --engine strata --config $c.json --port 8080 --host 127.0.0.1 > ../tune/logs/$c-final.server.log 2>&1 &
  SP=$!
  for i in $(seq 1 120); do sleep 5; curl -s -m 2 http://127.0.0.1:8080/v1/models >/dev/null && break; done
  .venv/bin/python ../tune/eval_server.py ${c#strata-}-final 2>&1 | tee ../tune/eval-${c#strata-}-final.log | grep "^=="
  kill $SP; wait $SP 2>/dev/null
  for i in $(seq 1 60); do curl -s -m 1 http://127.0.0.1:8080/v1/models >/dev/null || break; sleep 2; done
  for i in $(seq 1 30); do pgrep -f "strata(-poly)? .*--serve" >/dev/null || break; sleep 2; done; sleep 5
done
echo "=== ALL DONE $(date +%T)"
