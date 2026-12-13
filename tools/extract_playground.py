"""Extract docs playground examples (JS object literals in the compiled pages) and pair
them with the recorded JSON answers shown on the same page.  Parsing only; nothing from
the pages is executed."""
from __future__ import annotations

import json
import os
import re
import sys


def decode_flight(html: str) -> str:
    out = []
    for m in re.finditer(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)', html, flags=re.S):
        try:
            out.append(json.loads(m.group(1)))
        except json.JSONDecodeError:
            pass
    return "".join(out) if out else html


def unesc(t: str) -> str:
    def rep(m):
        c = m.group(1)
        if c[0] == "u":
            return chr(int(c[1:], 16))
        return {"n": "\n", "t": "\t", "r": "\r"}.get(c, c)
    return re.sub(r"\\(u[0-9a-fA-F]{4}|.)", rep, t, flags=re.S)


class P:
    def __init__(self, s, i):
        self.s, self.i = s, i

    def ws(self):
        while self.i < len(self.s) and self.s[self.i] in " \t\r\n":
            self.i += 1

    def string(self):
        q = self.s[self.i]
        self.i += 1
        buf = []
        while True:
            ch = self.s[self.i]
            if ch == "\\":
                nxt = self.s[self.i + 1]
                if nxt == "u":
                    buf.append(chr(int(self.s[self.i + 2:self.i + 6], 16)))
                    self.i += 6
                    continue
                if nxt == "x":
                    buf.append(chr(int(self.s[self.i + 2:self.i + 4], 16)))
                    self.i += 4
                    continue
                buf.append({"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "0": "\0"}.get(nxt, nxt))
                self.i += 2
                continue
            if ch == q:
                self.i += 1
                return "".join(buf)
            if q == "`" and ch == "$" and self.s[self.i + 1] == "{":
                raise ValueError("template interpolation")
            buf.append(ch)
            self.i += 1

    def value(self):
        self.ws()
        s, ch = self.s, self.s[self.i]
        if ch == "{":
            self.i += 1
            obj = {}
            while True:
                self.ws()
                if s[self.i] == "}":
                    self.i += 1
                    return obj
                if s[self.i] in "`\"'":
                    key = self.string()
                else:
                    m = re.compile(r"[A-Za-z_$][\w$]*|\d+(?:\.\d+)?").match(s, self.i)
                    if not m:
                        raise ValueError("key at %d: %r" % (self.i, s[self.i:self.i + 30]))
                    key = m.group(0)
                    self.i = m.end()
                self.ws()
                if s[self.i] != ":":
                    raise ValueError("expected ':'")
                self.i += 1
                obj[key] = self.value()
                self.ws()
                if s[self.i] == ",":
                    self.i += 1
        if ch == "[":
            self.i += 1
            arr = []
            while True:
                self.ws()
                if s[self.i] == "]":
                    self.i += 1
                    return arr
                arr.append(self.value())
                self.ws()
                if s[self.i] == ",":
                    self.i += 1
        if ch in "`\"'":
            return self.string()
        if s.startswith('\\"', self.i):
            # a string that is still JSON-escaped one level deeper: \"...\"
            j = self.i + 2
            while not (s[j] == "\\" and s[j + 1] == '"'):
                j += 2 if s[j] == "\\" else 1
            raw = s[self.i + 2:j]
            self.i = j + 2
            return unesc(unesc(raw))
        for lit, val in (("null", None), ("true", True), ("false", False), ("!0", True), ("!1", False),
                         ("void 0", None)):
            if s.startswith(lit, self.i):
                self.i += len(lit)
                return val
        m = re.compile(r"-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?").match(s, self.i)
        if m:
            self.i = m.end()
            txt = m.group(0)
            return float(txt) if any(c in txt for c in ".eE") else int(txt)
        raise ValueError("value at %d: %r" % (self.i, s[self.i:self.i + 40]))


def examples(decoded: str):
    out = []
    for m in re.finditer(r"TypesafeExample,\{", decoded):
        i = decoded.find("example:{", m.end(), m.end() + 400)
        if i < 0:
            continue
        try:
            ex = P(decoded, i + len("example:")).value()
        except (ValueError, IndexError) as e:
            out.append({"_error": str(e)})
            continue
        out.append(ex)
    return out


def main(doc_dir: str, dst: str):
    html_dir, md_dir = os.path.join(doc_dir, "html"), os.path.join(doc_dir, "md")
    pairs, unpaired, errors = [], [], 0
    for name in sorted(os.listdir(html_dir)):
        base = name[:-5]
        exs = examples(decode_flight(open(os.path.join(html_dir, name), encoding="utf-8", errors="replace").read()))
        if not exs:
            continue
        md_path = os.path.join(md_dir, base + ".md")
        md = open(md_path, encoding="utf-8").read() if os.path.exists(md_path) else ""
        # ordered events on the page: playground markers and json code blocks
        events = [(m.start(), "ex", None) for m in re.finditer(r"Try it in the Playground", md)]
        for m in re.finditer(r"```json[^\n]*\n(.*?)```", md, flags=re.S):
            try:
                body = json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
            if isinstance(body, dict) and isinstance(body.get("answers"), dict):
                events.append((m.start(), "resp", body))
        events.sort(key=lambda e: e[0])
        k, current = -1, None
        resp_for = {}
        for _, kind, body in events:
            if kind == "ex":
                k += 1
                current = k
            elif current is not None and current < len(exs) and current not in resp_for:
                ex = exs[current]
                if "_error" not in ex and set(ex.get("questions", {})) == set(body["answers"]):
                    resp_for[current] = body
        for idx, ex in enumerate(exs):
            if "_error" in ex:
                errors += 1
                continue
            req = {"model": ex.get("model", "jev-latest"), "state": ex.get("state"), "questions": ex.get("questions")}
            if "assets" in ex:
                req["assets"] = ex["assets"]
            rec = {"source": "https://docs.typesafe.ai/" + base.replace("_", "/", 1), "request": req}
            if idx in resp_for:
                rec["response"] = resp_for[idx]
                pairs.append(rec)
            else:
                unpaired.append(rec)
    with open(dst, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(dst.replace(".jsonl", "_unpaired.jsonl"), "w", encoding="utf-8") as f:
        for p in unpaired:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"paired={len(pairs)} (answers={sum(len(p['response']['answers']) for p in pairs)}) "
          f"unpaired={len(unpaired)} parse_errors={errors}")
    for p in pairs:
        print("  PAIR ", p["source"].split("typesafe.ai/")[1], list(p["request"]["questions"])[:4], p["response"].get("usage"))
    for p in unpaired:
        print("  NORESP", p["source"].split("typesafe.ai/")[1], list(p["request"]["questions"])[:4])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
