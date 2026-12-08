"""serve/minicpm5_dialect.py and MiniCPM5OutputParser: MiniCPM5's `<function name=..><param name=..>` calls (CDATA values) read by serve's parser.
    python -m pytest serve/test_minicpm5_dialect.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import frontend, minicpm5_dialect as D, toolformat  # noqa: E402

TOOLS = [{"name": "write_file", "parameters": {"type": "object", "properties": {
    "path": {"type": "string"}, "content": {"type": "string"}, "count": {"type": "integer"}}}},
         {"name": "ls", "parameters": {"type": "object", "properties": {}}}]
TPL = Path("/home/jerr/mellum1034/models/packs/minicpm5/tokenizer/chat_template.jinja")
CALL = ('I should write it.\n</think>\n\nSure.\n<function name="write_file"><param name="path">a.py</param>'
        '<param name="content"><![CDATA[x = 1 < 2\n# </param> stays\n]]></param><param name="count">3</param></function>')


def run(text, step=None):
    p = frontend.MiniCPM5OutputParser(thinking=True, tools=TOOLS)
    evs = []
    if step:
        for i in range(0, len(text), step):
            evs += p.feed(text[i:i + step])
    else:
        evs += p.feed(text)
    evs += p.finish("stop")
    return evs


def summary(evs):
    calls = [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"]
    content = "".join(e.text for e in evs if e.kind == "content")
    reasoning = "".join(e.text for e in evs if e.kind == "reasoning")
    return calls, content, reasoning


class T(unittest.TestCase):
    def test_format_detected(self):
        src = TPL.read_text()
        self.assertEqual(toolformat.tool_format(src), "minicpm5")
        self.assertIs(frontend.parser_for_template(src), frontend.MiniCPM5OutputParser)

    def test_translate(self):
        self.assertEqual(D.translate('<function name="ls"></function>'), "<tool_call>\n<function=ls>\n</function>\n</tool_call>")

    def test_call_whole_and_streamed(self):
        want = None
        for step in (None, 1, 3, 7):
            calls, content, reasoning = summary(run(CALL, step))
            self.assertEqual(len(calls), 1, (step, calls))
            name, args = calls[0]
            self.assertEqual(name, "write_file")
            args = args if isinstance(args, dict) else __import__("json").loads(args)
            self.assertEqual(args["path"], "a.py")
            self.assertEqual(args["content"], "x = 1 < 2\n# </param> stays\n")
            self.assertEqual(args["count"], 3)
            self.assertIn("Sure.", content)
            self.assertNotIn("function", content)
            self.assertIn("write it", reasoning)
            want = want or (calls, content.strip())
            self.assertEqual((calls, content.strip()), want)

    def test_parallel(self):
        calls, _, _ = summary(run('</think>\n<function name="ls"></function>\n<function name="ls"></function>', 2))
        self.assertEqual([c[0] for c in calls], ["ls", "ls"])

    def test_plain_text_lt(self):
        calls, content, _ = summary(run("</think>\na < b and <func is fine", 1))
        self.assertEqual(calls, [])
        self.assertEqual(content.strip(), "a < b and <func is fine")

    def test_force_text(self):
        self.assertEqual(D.force_text("<tool_call>\n<function=ls>\n"), '<function name="ls">')
        self.assertEqual(D.force_text("<tool_call>\n"), '<function name="')

    def test_caps(self):
        caps = frontend.ChatTemplate(TPL).caps
        self.assertTrue(caps["supports_tools"] and caps["supports_tool_calls"] and caps["supports_parallel_tool_calls"], caps)


if __name__ == "__main__":
    unittest.main()
