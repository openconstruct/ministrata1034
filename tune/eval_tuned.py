import json, re, subprocess, sys, time, urllib.request, urllib.error
HE_N, GSM_N = 40, 60

FC = [
    ({"name": "get_weather", "description": "Get current weather for a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}},
     "What's the weather in Austin right now, in fahrenheit?", "get_weather", {"city": "Austin", "units": "fahrenheit"}),
    ({"name": "send_email", "description": "Send an email", "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}, "required": ["to", "subject", "body"]}},
     "Email bob@example.com with subject 'Lunch?' and body 'Want to grab lunch at noon?'", "send_email", {"to": "bob@example.com", "subject": "Lunch?"}),
    ({"name": "create_event", "description": "Create a calendar event", "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "date": {"type": "string"}, "time": {"type": "string"}}, "required": ["title", "date"]}},
     "Schedule 'Dentist' on 2026-12-05 at 09:30", "create_event", {"title": "Dentist", "date": "2026-12-05", "time": "09:30"}),
    ({"name": "set_timer", "description": "Set a countdown timer", "parameters": {"type": "object", "properties": {"minutes": {"type": "integer"}, "label": {"type": "string"}}, "required": ["minutes"]}},
     "Set a 25 minute timer for pasta", "set_timer", {"minutes": 25, "label": "pasta"}),
    ({"name": "search_web", "description": "Search the web", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
     "Search the web for 'llama.cpp Swift support'", "search_web", {"query": "llama.cpp Swift support"}),
    ({"name": "read_file", "description": "Read a file from disk", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
     "Read the file /home/jerr/notes.txt", "read_file", {"path": "/home/jerr/notes.txt"}),
    ({"name": "convert_currency", "description": "Convert an amount between currencies", "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from": {"type": "string"}, "to": {"type": "string"}}, "required": ["amount", "from", "to"]}},
     "Convert 50 EUR to USD", "convert_currency", {"amount": 50, "from": "EUR", "to": "USD"}),
    ({"name": "book_flight", "description": "Search flights", "parameters": {"type": "object", "properties": {"origin": {"type": "string"}, "destination": {"type": "string"}, "date": {"type": "string"}, "passengers": {"type": "integer"}}, "required": ["origin", "destination", "date"]}},
     "Find flights from JFK to LAX on 2026-12-20 for 2 passengers", "book_flight", {"origin": "JFK", "destination": "LAX", "date": "2026-12-20", "passengers": 2}),
    ({"name": "translate", "description": "Translate text", "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "target_language": {"type": "string"}}, "required": ["text", "target_language"]}},
     "Translate 'good morning' into Spanish", "translate", {"text": "good morning", "target_language": "Spanish"}),
    ({"name": "get_stock_price", "description": "Get a stock price", "parameters": {"type": "object", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]}},
     "What is NVDA trading at?", "get_stock_price", {"symbol": "NVDA"}),
    ({"name": "add_todo", "description": "Add a todo item", "parameters": {"type": "object", "properties": {"task": {"type": "string"}, "priority": {"type": "string", "enum": ["low", "medium", "high"]}}, "required": ["task"]}},
     "Add a high priority todo: 'renew the domain'", "add_todo", {"task": "renew the domain", "priority": "high"}),
    ({"name": "play_music", "description": "Play a song or artist", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
     "Play some Miles Davis", "play_music", {"query": "Miles Davis"}),
    ({"name": "set_thermostat", "description": "Set thermostat temperature", "parameters": {"type": "object", "properties": {"temperature": {"type": "number"}, "mode": {"type": "string", "enum": ["heat", "cool", "auto"]}}, "required": ["temperature"]}},
     "Set the thermostat to 68 in heat mode", "set_thermostat", {"temperature": 68, "mode": "heat"}),
    ({"name": "order_pizza", "description": "Order a pizza", "parameters": {"type": "object", "properties": {"size": {"type": "string", "enum": ["small", "medium", "large"]}, "topping": {"type": "string"}}, "required": ["size", "topping"]}},
     "Order a large pepperoni pizza", "order_pizza", {"size": "large", "topping": "pepperoni"}),
    ({"name": "get_directions", "description": "Get directions", "parameters": {"type": "object", "properties": {"from": {"type": "string"}, "to": {"type": "string"}}, "required": ["from", "to"]}},
     "Directions from Martinsville to Roanoke", "get_directions", {"from": "Martinsville", "to": "Roanoke"}),
    ({"name": "create_reminder", "description": "Create a reminder", "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "when": {"type": "string"}}, "required": ["text", "when"]}},
     "Remind me to call mom tomorrow at 9am", "create_reminder", {"text": "call mom", "when": "tomorrow at 9am"}),
]

# ---------------- client ----------------
def chat(port, model, messages, max_tokens=2048, tools=None):
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    if tools:
        body["tools"] = [{"type": "function", "function": t} for t in tools]
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1200) as r:
        d = json.loads(r.read())
    dt = time.time() - t0
    msg = d["choices"][0]["message"]
    return msg.get("content") or "", msg.get("tool_calls") or [], d.get("usage", {}), dt

# ---------------- suites ----------------
def run_humaneval(port, model, rows):
    passed, details = 0, []
    for r in rows:
        prompt = ("Complete this Python function. Reply with only the code, no explanation.\n\n```python\n"
                  + r["prompt"] + "```")
        try:
            content, _, usage, dt = chat(port, model, [{"role": "user", "content": prompt}])
        except Exception as e:
            details.append({"task": r["task_id"], "pass": False, "err": str(e)[:100]})
            continue
        m = re.search(r"```(?:python)?\n(.*?)```", content, re.S)
        code = m.group(1) if m else content
        if f"def {r['entry_point']}" not in code:
            code = r["prompt"] + code
        else:   # a whole function written anew: keep the prompt's imports (typing's List etc.), as HumanEval's scoring does
            code = "".join(l for l in r["prompt"].splitlines(True) if l.startswith(("import ", "from "))) + code
        prog = code + "\n\n" + r["test"] + f"\n\ncheck({r['entry_point']})\nprint('PASS')\n"
        try:
            p = subprocess.run([sys.executable, "-c", prog], capture_output=True, text=True, timeout=15, cwd="/tmp")
            ok = p.returncode == 0 and "PASS" in p.stdout
        except Exception:
            ok = False
        passed += ok
        details.append({"task": r["task_id"], "pass": bool(ok), "tok": usage.get("completion_tokens"), "s": round(dt, 1)})
        print(f"    HE {r['task_id']}: {'pass' if ok else 'fail'} ({usage.get('completion_tokens')} tok, {dt:.0f}s)", flush=True)
    return {"passed": passed, "total": len(rows), "details": details}

def run_gsm8k(port, model, rows):
    passed, details = 0, []
    for i, r in enumerate(rows):
        prompt = r["q"] + "\n\nSolve step by step, then finish with a line of the form: #### <number>"
        try:
            content, _, usage, dt = chat(port, model, [{"role": "user", "content": prompt}])
        except Exception as e:
            details.append({"i": i, "pass": False, "err": str(e)[:100]})
            continue
        m = re.search(r"####\s*([\-0-9,\.]+)", content)
        if m:
            got = m.group(1).replace(",", "")
        else:
            nums = re.findall(r"[\-0-9][0-9,\.]*", content)
            got = nums[-1].replace(",", "") if nums else ""
        try:
            ok = abs(float(got) - r["gold"]) < 1e-6
        except Exception:
            ok = False
        passed += ok
        details.append({"i": i, "pass": bool(ok), "got": got, "gold": r["gold"], "tok": usage.get("completion_tokens"), "s": round(dt, 1)})
        print(f"    GSM {i}: {'pass' if ok else 'fail'} got={got} gold={r['gold']} ({usage.get('completion_tokens')} tok, {dt:.0f}s)", flush=True)
    return {"passed": passed, "total": len(rows), "details": details}

def norm(v):
    if isinstance(v, float) and v == int(v):
        return str(int(v))
    return str(v).strip().lower()

def run_fc(port, model):
    passed, details = 0, []
    for tool, user, name, args in FC:
        try:
            content, calls, usage, dt = chat(port, model, [{"role": "user", "content": user}], max_tokens=512, tools=[tool])
        except Exception as e:
            details.append({"want": name, "pass": False, "err": str(e)[:100]})
            continue
        got_name, got_args = None, {}
        if calls:
            f = calls[0].get("function", {})
            got_name = f.get("name")
            try:
                got_args = json.loads(f.get("arguments") or "{}")
            except Exception:
                got_args = {}
        if got_name is None:
            m = re.search(r"\{.*\}", content, re.S)
            if m:
                try:
                    j = json.loads(m.group(0))
                    got_name = j.get("name") or j.get("function")
                    got_args = j.get("arguments") or j.get("args") or {}
                except Exception:
                    pass
        ok = got_name == name and all(norm(got_args.get(k, "")) == norm(v) for k, v in args.items())
        passed += ok
        details.append({"want": name, "got": got_name, "pass": bool(ok), "s": round(dt, 1)})
        print(f"    FC {name}: {'pass' if ok else 'fail'} got={got_name} ({dt:.0f}s)", flush=True)
    return {"passed": passed, "total": len(FC), "details": details}

# ---------------- main ----------------
