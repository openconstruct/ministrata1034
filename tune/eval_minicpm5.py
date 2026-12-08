"""Quality eval for MiniCPM5 against an already running server (run-minicpm5.sh [-nothink]), same suites/sizes as eval_tuned.py.
    python3 tune/eval_minicpm5.py <label> [port]
Results -> tune/results/minicpm5-<label>.json"""
import json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_tuned as E
E.EVAL = HERE / "evaldata_root"            # load_* read EVAL/harness/data/...
def _he(n):
    import gzip; return [json.loads(l) for l in gzip.open(HERE/"evaldata/HumanEval.jsonl.gz", "rt")][:n]
def _gsm(n):
    out = []
    for l in list(open(HERE/"evaldata/gsm8k-test.jsonl"))[:n]:
        r = json.loads(l); out.append({"q": r["question"], "gold": float(r["answer"].split("####")[-1].strip().replace(",", ""))})
    return out
label = sys.argv[1]; port = int(sys.argv[2]) if len(sys.argv) > 2 else 8080
model = "minicpm5"
res = {"label": label, "port": port}
t0 = time.time()
print("  -- humaneval", flush=True); res["humaneval"] = E.run_humaneval(port, model, _he(E.HE_N))
print("  -- gsm8k", flush=True);     res["gsm8k"] = E.run_gsm8k(port, model, _gsm(E.GSM_N))
print("  -- function calling", flush=True); res["fc"] = E.run_fc(port, model)
res["wall_s"] = round(time.time() - t0)
(HERE/"results").mkdir(exist_ok=True)
out = HERE/"results"/f"minicpm5-{label}.json"; out.write_text(json.dumps(res, indent=1))
print(f"== {label}: HE {res['humaneval']['passed']}/{res['humaneval']['total']}  GSM {res['gsm8k']['passed']}/{res['gsm8k']['total']}  "
      f"FC {res['fc']['passed']}/{res['fc']['total']}  ({res['wall_s']}s) -> {out}", flush=True)
