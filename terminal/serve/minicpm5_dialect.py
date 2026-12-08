"""MiniCPM5's tool-call spelling, translated to the Qwen form serve's OutputParser reads.

MiniCPM5's chat template documents (and the model writes) a call with no `<tool_call>` wrapper:

    <function name="NAME"><param name="K">V</param><param name="K2"><![CDATA[multi-line <value>]]></param></function>

serve's OutputParser reads `<tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n</function>\\n</tool_call>`.  `MiniCPM5Dialect.feed()`
turns the first into the second as the text arrives (a tag split across deltas is held back until it is complete; a value is passed on as it comes,
so a long file write still streams).  A CDATA wrapper is dropped and its contents passed on verbatim (a `</param>` inside it is value text).
Reasoning already uses `<think>` / `</think>`, so it passes through.  The prompt side is not touched: the template renders history in its own spelling.
"""
from __future__ import annotations

import re

FUNC, FUNC_END = '<function name="', "</function>"
PARAM, PARAM_END = '<param name="', "</param>"
CDATA, CDATA_END = "<![CDATA[", "]]>"
QEND = '">'

#: the tags each state looks for (anything else is text; a `<` in a value is part of the value)
_TAGS = {
    "text": (FUNC,),
    "name": (QEND,),
    "args": (PARAM, FUNC_END),
    "key": (QEND,),
    "value": (CDATA, PARAM_END),
    "cdata": (CDATA_END,),
    "aftercdata": (CDATA, PARAM_END),
}
_MAX_TAG = max(len(t) for ts in _TAGS.values() for t in ts)


class MiniCPM5Dialect:
    """Stateful: one per reply."""

    def __init__(self):
        self.state = "text"
        self.buf = ""
        self.acc = ""
        self.calls = 0
        self.value_started = False

    def _split(self, tags):
        """-> (index of the earliest complete tag or -1, that tag, index where a possible partial tag starts or -1)."""
        best, which = -1, None
        for t in tags:
            i = self.buf.find(t)
            if i >= 0 and (best < 0 or i < best):
                best, which = i, t
        if best >= 0:
            return best, which, -1
        start = max(0, len(self.buf) - _MAX_TAG + 1)
        for j in range(start, len(self.buf)):
            tail = self.buf[j:]
            if any(t.startswith(tail) for t in tags):
                return -1, None, j
        return -1, None, -1

    def feed(self, text: str = "", final: bool = False) -> str:
        self.buf += text
        out: list[str] = []
        while True:
            i, tag, hold = self._split(_TAGS[self.state])
            if tag is None:
                end = len(self.buf) if (hold < 0 or final) else hold
                chunk, self.buf = self.buf[:end], self.buf[end:]
                self._text(chunk, out)
                break
            chunk, self.buf = self.buf[:i], self.buf[i + len(tag):]
            self._text(chunk, out)
            self._tag(tag, chunk, out)
        if final:
            out.append(self._finish())
        return "".join(out)

    def _text(self, chunk: str, out: list) -> None:
        if not chunk:
            return
        s = self.state
        if s in ("text", "cdata"):
            out.append(chunk)
        elif s == "value":
            # hold leading whitespace until we know whether a CDATA block follows (whitespace before it is not value)
            if not self.value_started:
                if not chunk.strip():
                    self.acc += chunk
                    return
                chunk, self.acc = self.acc + chunk, ""
                self.value_started = True
            out.append(chunk)
        elif s in ("name", "key"):
            self.acc += chunk
        # "args" / "aftercdata": the text between the tags is dropped

    def _tag(self, tag: str, chunk: str, out: list) -> None:
        s = self.state
        if s == "text":
            self.state, self.acc = "name", ""
        elif s == "name":
            self.calls += 1
            out.append(f"<tool_call>\n<function={self.acc.strip()}>\n")
            self.acc, self.state = "", "args"
        elif s == "args":
            if tag == PARAM:
                self.state, self.acc = "key", ""
            else:
                out.append("</function>\n</tool_call>")
                self.state = "text"
        elif s == "key":
            out.append(f"<parameter={self.acc.strip()}>\n")
            self.acc, self.state, self.value_started = "", "value", False
        elif s in ("value", "aftercdata"):
            if tag == CDATA:
                self.acc, self.value_started, self.state = "", True, "cdata"
            else:
                if not self.value_started:
                    out.append(self.acc)           # a whitespace-only plain value stays what it was
                self.acc = ""
                out.append("\n</parameter>\n")
                self.state = "args"
        elif s == "cdata":
            self.state = "aftercdata"

    def _finish(self) -> str:
        """The reply ended inside a call: say what was open, so the parser sees a cut call the way it would see a cut Qwen call."""
        tail = ""
        if self.state == "name":
            tail = f"<tool_call>\n<function={self.acc.strip()}>"
        elif self.state == "key":
            tail = f"<parameter={self.acc.strip()}>"
        self.state, self.acc = "text", ""
        return tail


def force_text(force):
    """forced_call's opening (Qwen's spelling) in MiniCPM5's: `<tool_call>\\n<function=NAME>\\n` -> `<function name="NAME">`,
    and a bare `<tool_call>\\n` (any declared tool) -> `<function name="`."""
    if not isinstance(force, str):
        return force
    m = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not m:
        return force
    return FUNC + (m.group(1) + QEND if m.group(1) else "")


def translate(text: str) -> str:
    """The whole text at once (tests, the Monitor's views)."""
    return MiniCPM5Dialect().feed(text, final=True)
