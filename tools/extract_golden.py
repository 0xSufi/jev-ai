"""Extract recorded (request, response) pairs from the official TypeSafe docs dump.

The docs show each request as a Python SDK snippet and the recorded jev answer as a
JSON block.  We never execute the snippets: a tiny AST interpreter evaluates only
literals, earlier literal assignments, and the SDK question constructors.
"""
from __future__ import annotations

import ast
import json
import re
import sys

UNSAFE = object()


class Skip(Exception):
    pass


def q_noul(instructions=None, criteria=None):
    q = {"type": "noul"}
    if instructions is not None:
        q["instructions"] = instructions
    if criteria is not None:
        q["criteria"] = criteria
    return q


def q_choice(instructions=None, criteria=None):
    q = {"type": "choice"}
    if instructions is not None:
        q["instructions"] = instructions
    q["criteria"] = criteria
    return q


def q_score(instructions=None, criteria=None):
    q = {"type": "score"}
    if instructions is not None:
        q["instructions"] = instructions
    q["criteria"] = list(criteria) if criteria is not None else None
    return q


def q_box(instructions=None):
    q = {"type": "box"}
    if instructions is not None:
        q["instructions"] = instructions
    return q


def noul_criteria(true=None, false=None):
    out = {}
    if true is not None:
        out["true"] = true
    if false is not None:
        out["false"] = false
    return out


CTORS = {"Noul": q_noul, "Choice": q_choice, "Score": q_score, "Box": q_box,
         "NoulCriteria": noul_criteria}


def ev(node, env):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        raise Skip(f"unbound {node.id}")
    if isinstance(node, ast.Dict):
        out = {}
        for k, v in zip(node.keys, node.values):
            if k is None:
                inner = ev(v, env)
                if not isinstance(inner, dict):
                    raise Skip("bad ** spread")
                out.update(inner)
            else:
                out[ev(k, env)] = ev(v, env)
        return out
    if isinstance(node, (ast.List, ast.Tuple)):
        return [ev(e, env) for e in node.elts]
    if isinstance(node, ast.JoinedStr):
        parts = []
        for v in node.values:
            if isinstance(v, ast.Constant):
                parts.append(str(v.value))
            elif isinstance(v, ast.FormattedValue) and v.format_spec is None and v.conversion == -1:
                parts.append(str(ev(v.value, env)))
            else:
                raise Skip("fstring")
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a, b = ev(node.left, env), ev(node.right, env)
        if isinstance(a, str) and isinstance(b, str):
            return a + b
        raise Skip("binop")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = ev(node.operand, env)
        if isinstance(v, (int, float)):
            return -v
        raise Skip("unary")
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in CTORS:
        if any(k.arg is None for k in node.keywords):
            raise Skip("**kwargs")
        args = [ev(a, env) for a in node.args]
        kwargs = {k.arg: ev(k.value, env) for k in node.keywords}
        return CTORS[node.func.id](*args, **kwargs)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
        return {k.arg: ev(k.value, env) for k in node.keywords}
    raise Skip(type(node).__name__)


def requests_in(code: str):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    env, found = {}, []
    for node in ast.walk(tree):
        pass
    # ordered walk: collect simple literal assignments, then system_one calls
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                env[node.targets[0].id] = ev(node.value, env)
            except Skip:
                pass
    # second pass so that assignments that depend on later-walked names resolve
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id not in env:
                try:
                    env[node.targets[0].id] = ev(node.value, env)
                except Skip:
                    pass
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "system_one":
            try:
                kw = {k.arg: ev(k.value, env) for k in node.keywords if k.arg in ("state", "questions", "model")}
                pos = [ev(a, env) for a in node.args]
            except Skip:
                continue
            if "state" not in kw and pos:
                kw["state"] = pos[0]
            if "questions" not in kw and len(pos) > 1:
                kw["questions"] = pos[1]
            if isinstance(kw.get("questions"), dict) and "state" in kw and kw["questions"]:
                if all(isinstance(q, dict) and "type" in q for q in kw["questions"].values()):
                    found.append({"model": kw.get("model", "jev-latest"), "state": kw["state"],
                                  "questions": kw["questions"]})
    return found


def main(src: str, dst: str):
    text = open(src, encoding="utf-8").read()
    # split the dump into pages
    pages = re.split(r"\n(?=# [^\n]+\nSource: )", text)
    pairs, seen = [], set()
    for page in pages:
        m = re.match(r"\s*# ([^\n]+)\nSource: (\S+)", page)
        title, url = (m.group(1), m.group(2)) if m else ("?", "?")
        blocks = [(b.start(), b.group(1).lower(), b.group(2))
                  for b in re.finditer(r"```(\w+)[^\n]*\n(.*?)```", page, flags=re.S)]
        pending = []
        for _, lang, body in blocks:
            if lang == "python":
                reqs = requests_in(body)
                if reqs:
                    pending = reqs
            elif lang == "json" and pending:
                try:
                    resp = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if not (isinstance(resp, dict) and isinstance(resp.get("answers"), dict)):
                    continue
                for req in pending:
                    if set(req["questions"]) == set(resp["answers"]):
                        key = json.dumps([req, resp], sort_keys=True)
                        if key not in seen:
                            seen.add(key)
                            pairs.append({"source": url, "title": title, "request": req, "response": resp})
                        pending = []
                        break
    with open(dst, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    nq = sum(len(p["request"]["questions"]) for p in pairs)
    print(f"{len(pairs)} request/response pairs, {nq} recorded answers -> {dst}")
    for p in pairs:
        types = sorted({q["type"] for q in p["request"]["questions"].values()})
        print(f"  {p['response'].get('model')}  q={len(p['request']['questions'])} {types}  usage={p['response'].get('usage')}  {p['source'].rsplit('/',1)[-1]}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
