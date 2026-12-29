#!/usr/bin/env python3
"""Adapt a restricted subset of Gretel's training schemas to Python, with SQLite oracles."""

import argparse
import ast
import json
import re
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.tokenizer_hf import HFTokenizer
from scripts.download_python_data import download
from scripts.prepare_analyst import Example, verify
from scripts.prepare_expansion import EXCLUDE, Screen, pack, shape

SOURCE = "gretelai/synthetic_text_to_sql"
REVISION = "740ab236e64503fba51be1101df7a1be83bf455d"
FILE = "synthetic_text_to_sql_train.snappy.parquet"
SHA256 = "2bee9ac07cf5057d36b5ea30fb47d948697e882f42bd1cc661185396287c0180"
# Only these tokens can affect program structure. A source query, source DDL
# or user prompt is never evaluated, interpolated into SQL, or used as code.
WORD = r"[A-Za-z][A-Za-z0-9_]{0,48}"
QUERY = re.compile(
    rf"SELECT\s+(?:(?P<key>{WORD})\s*,\s*)?(?P<op>SUM|COUNT|AVG|MIN|MAX)\("
    rf"(?P<distinct>DISTINCT\s+)?(?P<field>\*|{WORD})(?:\s*\*\s*(?P<factor>{WORD}))?\)"
    rf"(?:\s+AS\s+{WORD})?\s+FROM\s+(?P<table>{WORD})"
    rf"(?:\s+WHERE\s+(?P<conditions>.{{1,180}}?))?(?:\s+GROUP\s+BY\s+(?P<group>{WORD}))?;?",
    re.I | re.ASCII,
)
FILTER = re.compile(
    rf"({WORD})\s*(=|>=|<=|>|<|!=|<>)\s*('[a-zA-Z0-9 ,./_%-]{{1,50}}'|-?[0-9]{{1,9}}(?:\.[0-9]{{1,5}})?)",
    re.ASCII,
)
# Fully qualified two-table inner joins. The grouping and measurement must
# come from opposite tables. Recognize aliases, but never execute source SQL.
JOIN = re.compile(
    rf"SELECT\s+({WORD})\.({WORD})(?:\s+AS\s+{WORD})?,\s*"
    rf"(SUM|AVG|COUNT|MIN|MAX)\(({WORD})\.({WORD})\)(?:\s+AS\s+{WORD})?"
    rf"\s+FROM\s+({WORD})(?:\s+(?:AS\s+)?({WORD}))?\s+(?:INNER\s+)?JOIN\s+({WORD})"
    rf"(?:\s+(?:AS\s+)?({WORD}))?\s+ON\s+({WORD})\.({WORD})\s*=\s*({WORD})\.({WORD})"
    rf"\s+GROUP\s+BY\s+({WORD})\.({WORD});?",
    re.I | re.ASCII,
)
OPERATORS = {
    "=": "==",
    "<>": "!=",
    "!=": "!=",
    ">": ">",
    "<": "<",
    ">=": ">=",
    "<=": "<=",
}
LABELS = {
    "SUM": "sum",
    "COUNT": "count",
    "AVG": "arithmetic mean",
    "MIN": "minimum",
    "MAX": "maximum",
}
SKIP = re.compile(
    r"(?i)health|defense|biolog|pharma|cyber|security|biotech|chemical|blockchain|medicine|cannabis"
)


@dataclass(frozen=True)
class Query:
    table: str
    key: str | None
    op: str
    field: str
    factor: str | None
    distinct: bool
    filters: tuple


def parse_query(text):
    m = QUERY.fullmatch(text.strip())
    if not m or m["key"] != m["group"]:
        return None
    op = m["op"].upper()
    if m["field"] == "*" and (op != "COUNT" or m["distinct"] or m["factor"]):
        return None
    if m["distinct"] and (op != "COUNT" or m["factor"]):
        return None
    if m["factor"] and op not in ("AVG", "SUM"):
        return None
    filters = []
    if m["conditions"]:
        for cond in re.split(r"\s+AND\s+", m["conditions"], flags=re.I):
            match = FILTER.fullmatch(cond)
            if not match:
                return None
            name, sign, literal = match.groups()
            if literal.startswith("'"):
                if sign not in ("=", "!=", "<>"):
                    return None
                value = literal[1:-1]
            else:
                value = float(literal) if "." in literal else int(literal)
            filters.append((name, sign, value))
    # Require unambiguous types and independently variable filter columns.
    names = [n for n in [m["key"], m["field"], m["factor"]] if n and n != "*"] + [
        f[0] for f in filters
    ]
    if (
        len(filters) > 2
        or not names
        or len(set(n.lower() for n in names)) != len(names)
    ):
        return None
    return Query(
        m["table"],
        m["key"],
        op,
        m["field"],
        m["factor"],
        bool(m["distinct"]),
        tuple(filters),
    )


def script(q):
    """Fixed Python templates; field names and filter operands are literals."""
    column = f"row[{q.field!r}]"
    value = "1" if q.field == "*" else column
    title = "rows" if q.field == "*" else q.field
    if q.factor:
        value += f" * row[{q.factor!r}]"
        title += " times " + q.factor
    if q.distinct:
        title = "distinct " + title + " values"
    elif q.op == "COUNT" and q.field != "*":
        title += " values"
    metric = LABELS[q.op] + " of " + title
    requirement = f"Report the {metric}"
    if q.key:
        requirement += f" by {q.key} as an object keyed by its string values"
    requirement += "."
    filters = []
    for name, sign, operand in q.filters:
        filters.append(f"row[{name!r}] {OPERATORS[sign]} {operand!r}")
    prompt = (
        f"Use only standard Python. Read a JSON array of {q.table} records from stdin. "
    )
    if filters:
        prompt += (
            "Include only rows where "
            + " and ".join(f"{n} {op} {v!r}" for n, op, v in q.filters)
            + ". "
        )
    prompt += requirement + " Fields are present and non-null."
    if q.op != "COUNT":
        prompt += " Measurements are numeric."
    if not q.key:
        prompt += " For no matches use " + ("0" if q.op == "COUNT" else "null") + "."
    if q.distinct:
        prompt += f" {q.field} values are strings."
    prompt += " Print JSON."
    imports = "import json\nimport sys\n"
    if q.op == "AVG":
        imports += "from statistics import mean\n"
    code = imports + "\nrows = json.load(sys.stdin)\n"
    guard = " and ".join(filters)
    aggregation = {
        "SUM": "sum(xs)",
        "COUNT": "len(set(xs))" if q.distinct else "len(xs)",
        "MIN": "min(xs)",
        "MAX": "max(xs)",
        "AVG": "mean(xs)",
    }[q.op]
    if q.key:
        code += "groups = {}\nfor row in rows:\n"
        if guard:
            code += f"    if not ({guard}):\n        continue\n"
        code += f"    groups.setdefault(row[{q.key!r}], []).append({value})\n"
        code += f"result = {{key: {aggregation} for key, xs in groups.items()}}\n"
    else:
        suffix = " if " + guard if guard else ""
        code += f"xs = [{value} for row in rows{suffix}]\n"
        empty = "" if q.op == "COUNT" else " if xs else None"
        code += f"result = {aggregation}{empty}\n"
    return prompt, code + "print(json.dumps(result, allow_nan=False))\n"


def join_task(text):
    match = JOIN.fullmatch(text.strip())
    if not match:
        return None
    (
        group,
        key,
        op,
        facts,
        field,
        a,
        alias_a,
        b,
        alias_b,
        left,
        lk,
        right,
        rk,
        by,
        bk,
    ) = match.groups()
    tables = {alias_a or a: a, alias_b or b: b}
    columns = {left: lk, right: rk}
    if (
        (group, key) != (by, bk)
        or a.lower() == b.lower()
        or group == facts
        or set(tables) != {group, facts}
        or columns.keys() != tables.keys()
    ):
        return None
    if any(
        v.upper() in {"INNER", "FULL", "OUTER", "RIGHT", "LEFT", "CROSS"}
        for v in (alias_a, alias_b)
        if v
    ):
        return None
    dim, events = tables[group], tables[facts]
    pk, fk = columns[group], columns[facts]
    if key == pk or field == fk:
        return None
    op = op.upper()
    prompt = (
        f"Use the Python standard library. Read a JSON object with two arrays, {dim} and {events}, from stdin. "
        f"Join every pair where {dim}.{pk} equals {events}.{fk}, including repeated matches. "
        f"Print a JSON dictionary of the {LABELS[op]} of {events}.{field} grouped by {dim}.{key}. "
        "IDs and group labels are strings, measurements are numeric. Omit unmatched records."
    )
    agg = {
        "SUM": "sum(xs)",
        "AVG": "sum(xs) / len(xs)",
        "MIN": "min(xs)",
        "MAX": "max(xs)",
        "COUNT": "len(xs)",
    }[op]
    code = (
        "import json\nimport sys\n\ndata = json.load(sys.stdin)\nindex = {}\n"
        f"for row in data[{dim!r}]:\n    index.setdefault(row[{pk!r}], []).append(row[{key!r}])\n"
        f"groups = {{}}\nfor event in data[{events!r}]:\n    for label in index.get(event[{fk!r}], []):\n"
        f"        groups.setdefault(label, []).append(event[{field!r}])\n"
        f"result = {{label: {agg} for label, xs in groups.items()}}\nprint(json.dumps(result, allow_nan=False))\n"
    )
    return prompt, code, dim, pk, key, events, fk, field, op


def check_join(db, task):
    prompt, code, dim, pk, key, events, fk, field, op = task
    groups = [("01", "A"), ("02", "B"), ("01", "A"), ("03", "B"), ("04", "C")]
    measures = [("01", 2), ("01", -1.5), ("02", 0), ("03", 8), ("missing", 12)]
    cases = [
        ([], measures),
        (groups, []),
        (groups, measures),
        (groups[:2], measures[1:]),
    ]
    for dims, facts in cases:
        db.execute("DELETE FROM labels")
        db.execute("DELETE FROM measures")
        db.executemany("INSERT INTO labels VALUES (?,?)", dims)
        db.executemany("INSERT INTO measures VALUES (?,?)", facts)
        answer = dict(
            db.execute(
                f"SELECT label,{op}(value) FROM labels JOIN measures USING(id) GROUP BY label"
            )
        )
        data = {
            dim: [{pk: i, key: k} for i, k in dims],
            events: [{fk: i, field: v} for i, v in facts],
        }
        verify(Example("business", prompt, code, answer), json.dumps(data))
    return len(cases)


def fixtures(q):
    def row(i, exclude=None):
        r = {}
        if q.key:
            r[q.key] = ["north", "north", "south", "01", "south", "north"][i]
        if q.field != "*":
            r[q.field] = (
                ["A", "A", "B", "C", "C", "D"][i]
                if q.distinct
                else [3, 3, 0, 1.5, -5, 9][i]
            )
        if q.factor:
            r[q.factor] = [1, 2, 3, 2, 1, 0][i]
        for j, (name, sign, value) in enumerate(q.filters):
            if isinstance(value, str):
                other = value + "!"
            else:
                other = value + (-1 if sign in ("<", ">=") else 1)
            use_equal = sign in ("=", "<=", ">=")
            r[name] = value if use_equal != (j == exclude) else other
        return r

    yield []
    yield [row(4)]
    yield [row(i) for i in range(6)] + [row(5, j) for j in range(len(q.filters))]
    if q.filters:
        yield [row(j, j) for j in range(len(q.filters))]


def expected(db, q, rows):
    # Fixed table and column names, parameterized filters. No source SQL.
    db.execute("DELETE FROM observations")
    db.executemany(
        "INSERT INTO observations VALUES (?,?,?,?,?)",
        [
            (
                r.get(q.key),
                r.get(q.field),
                r.get(q.factor),
                *[r[n] for n, _, _ in q.filters],
                *([None] * (2 - len(q.filters))),
            )
            for r in rows
        ],
    )
    expr = "*" if q.field == "*" else "x"
    if q.factor:
        expr = "x * y"
    if q.distinct:
        expr = "DISTINCT x"
    select = "g, " if q.key else ""
    sql = f"SELECT {select}{q.op}({expr}) FROM observations"
    if q.filters:
        sql += " WHERE " + " AND ".join(
            f"f{i} {sign} ?" for i, (_, sign, _) in enumerate(q.filters)
        )
    if q.key:
        sql += " GROUP BY g"
    answer = db.execute(sql, [v for _, _, v in q.filters]).fetchall()
    return dict(answer) if q.key else answer[0][0]


def business_rows(path, counts):
    import pyarrow.parquet as pq

    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE observations(g,x,y,f0,f1)")
        db.execute("CREATE TABLE labels(id,label)")
        db.execute("CREATE TABLE measures(id,value)")
        for b in pq.ParquetFile(path).iter_batches(
            batch_size=256, columns=["id", "domain", "sql"], use_threads=False
        ):
            for row in b.to_pylist():
                counts["read"] += 1
                if SKIP.search(row["domain"]) or EXCLUDE.search(row["sql"]):
                    counts["out_of_scope"] += 1
                    continue
                q = parse_query(row["sql"])
                if q:
                    prompt, code = script(q)
                    checks = 0
                    for rows in fixtures(q):
                        result = expected(db, q, rows)
                        verify(
                            Example("business", prompt, code, result), json.dumps(rows)
                        )
                        checks += 1
                elif task := join_task(row["sql"]):
                    prompt, code = task[:2]
                    checks = check_join(db, task)
                else:
                    counts["unsupported"] += 1
                    continue
                yield dict(
                    id=row["id"],
                    domain=row["domain"],
                    operation="aggregate" if q else "join",
                    topic="business",
                    prompt=prompt,
                    code=code,
                    checks=checks,
                    group=shape(ast.parse(code)),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    args.source_dir.mkdir(exist_ok=True, parents=True)
    path = args.source_dir / FILE
    download(
        f"https://huggingface.co/datasets/{SOURCE}/resolve/{REVISION}/{FILE}",
        path,
        32363736,
        SHA256,
    )
    screen = Screen()
    for p in args.exclude:
        screen.reserve(p)
    meta = dict(
        source=SOURCE,
        revision=REVISION,
        license="Apache-2.0",
        files={FILE: SHA256},
        modifications="Train queries only. Restricted fields, operations and operands; new prompts, Python and fixtures.",
        verification="Local generated scripts compared to SQLite on independent fixtures",
    )
    counts = Counter()
    pack(
        args.output_dir,
        HFTokenizer(str(args.tokenizer)),
        business_rows(path, counts),
        screen,
        counts,
        ("business",),
        meta,
        shape_limit=100,
    )


if __name__ == "__main__":
    main()
