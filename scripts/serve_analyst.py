#!/usr/bin/env python3
"""Single-user loopback Chat Completions bridge for a local provider.

Accepts the compact analytics preset, not arbitrary tools or agent histories.
Only the host can access a dataset. No Python output is executed here.
"""

import argparse
import ast
import builtins
import json
import math
import re
import symtable
import sys
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from language_model.config import Config
from language_model.tokenizer_hf import HFTokenizer
from language_model.training.lm_trainer import load_checkpoint
from scripts.complete_python import adapter_layers, complete, mapped_model
from scripts.distill_common import contracts, parts
from scripts.download_python_data import sha256
from scripts.prepare_tool_calls import (
    CUES,
    OPERATIONS,
    ROUTE,
    TOOLS,
    decision,
    is_edit,
    route_input,
    supported,
)
from scripts.train_tool_head import Selector

MODEL = "python-analyst"
SYSTEM = "You are a Python analyst."
CLARIFY = "Please request a supported statistic on one backtick-marked column, describe the dataset, or ask for a Python script."
LIMIT = 32768
CODE_REJECTED = "I could not generate a complete Python program. Please specify the input, expected output and any edge cases."


def requested_function(tree, prompt):
    request = re.search(r"\b(?:a (?:python )?|python )?function\s+", prompt, re.I)
    if not request:
        return True
    tail = prompt[request.end() :]
    named = re.match(r"(?:named|called)\s+`?(\w+)", tail, re.I) or re.match(
        r"`?(\w+)\s*\(", tail
    )
    if not named and not request[0].lower().startswith(("a ", "python ")):
        return True
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and (not named or node.name == named[1])
        and any(
            not isinstance(stmt, ast.Pass)
            and not (
                isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
            )
            for stmt in node.body
        )
        for node in tree.body
    )


def input_keys(tree):
    """Literal reads on records iterated directly from json.load(sys.stdin)."""
    sources = {
        target.id
        for stmt in tree.body
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.value, ast.Call)
        and ast.unparse(stmt.value) == "json.load(sys.stdin)"
        for target in stmt.targets
        if isinstance(target, ast.Name)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            loops = [node]
        elif isinstance(
            node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        ):
            loops = node.generators
        else:
            continue
        rows = {
            loop.target.id
            for loop in loops
            if isinstance(loop.target, ast.Name)
            and isinstance(loop.iter, ast.Name)
            and loop.iter.id in sources
        }
        if rows:
            for read in ast.walk(node):
                if (
                    isinstance(read, ast.Subscript)
                    and isinstance(read.ctx, ast.Load)
                    and isinstance(read.value, ast.Name)
                    and read.value.id in rows
                    and isinstance(read.slice, ast.Constant)
                    and isinstance(read.slice.value, str)
                ):
                    yield read.slice.value


def single_statistic(tree, field):
    """Identify an exact known single-column script, without executing it."""
    candidate = ast.dump(tree)
    for idx, (kind, _, _, *expressions) in enumerate(contracts()):
        if idx in OPERATIONS:
            for expr in expressions:
                script = "".join(parts(kind, [field], expr))
                if candidate == ast.dump(ast.parse(script)):
                    return OPERATIONS[idx]
    return None


def matches_calculation(tree, field, prompt):
    """For a direct statistic in our one-column format, require matching code."""
    words = set(re.findall("[a-z]+", re.sub(r"`[^`]*`", "", prompt.lower())))
    requested = {op for op, cues in CUES.items() if words & cues}
    counts = {"negative", "missing", "distinct"}
    if not words & {"count", "counts", "many", "number", "often"}:
        requested -= counts
    if not requested:
        return True
    # A request for two statistics cannot be fulfilled by a single one.
    actual = single_statistic(tree, field)
    if actual:
        return requested == {actual}
    # A different expression in this exact scaffold can be a valid program
    # for a different task (e.g. the percentage missing instead of the count).
    # Do not treat a custom script or multi-stage workflow as this scaffold.
    if words & {"percent", "percentage", "ratio", "range"}:
        return True
    if len(requested) > 1 and not requested <= counts:
        return True
    expected = ast.parse("".join(parts("numeric", [field], "None")))
    if len(tree.body) != len(expected.body):
        return True
    assignment = tree.body[-2]
    if not isinstance(assignment, ast.Assign):
        return True
    expected.body[-2].value = assignment.value
    return ast.dump(tree) != ast.dump(expected)


def valid_program(source, prompt=""):
    """Static sanity checks, not a correctness guarantee or execution sandbox."""
    try:
        tree = ast.parse(source)
        compile(tree, "<model>", "exec")
        table = symtable.symtable(source, "<model>", "exec")
        if prompt and not requested_function(tree, prompt):
            return False
        if prompt:
            _, fields = route_input(prompt)
            keys = set(input_keys(tree))
            if (fields or re.search(r"\bjson\b", prompt, re.I)) and any(
                not re.search(rf"(?<!\w){re.escape(key)}(?!\w)", prompt) for key in keys
            ):
                return False
            if (
                keys
                and re.search(r"\bwhere\s+`[^`]+`\s+(?:equals?\b|==)", prompt, re.I)
                and not any(
                    isinstance(node, (ast.Eq, ast.In, ast.NotEq, ast.Is))
                    for node in ast.walk(tree)
                )
            ):
                return False
            if len(fields) == 1 and not matches_calculation(
                tree, fields["field1"], prompt
            ):
                return False
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return False
    if not tree.body or not any(
        isinstance(
            n,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
                ast.Call,
                ast.Assign,
                ast.AnnAssign,
            ),
        )
        for n in ast.walk(tree)
    ):
        return False
    known = set(vars(builtins)) | {"__name__", "__file__"}
    known.update(
        s.get_name() for s in table.get_symbols() if s.is_assigned() or s.is_imported()
    )
    scopes = [table]
    while scopes:
        scope = scopes.pop()
        if any(
            s.is_referenced() and s.is_global() and s.get_name() not in known
            for s in scope.get_symbols()
        ):
            return False
        scopes.extend(scope.get_children())
    return True


class Analyst:
    """One CPU backbone; switch only the last two blocks between requests."""

    def __init__(
        self, checkpoint, tokenizer, router=None, adapter=None, tool_head=None
    ):
        if router and tool_head:
            raise ValueError("Select one tool router")
        self.tok = HFTokenizer(str(tokenizer))
        state = load_checkpoint(checkpoint)
        self.tok.check_fingerprint(state["tokenizer"], str(checkpoint))
        self.model = mapped_model(
            Config.from_dict({**state["config"], "device": "cpu"}), state
        )
        parent = sha256(checkpoint)
        self.policy = None
        if router:
            policy = load_checkpoint(router)
            self.layers = adapter_layers(self.model, policy, parent, self.tok, ROUTE)
            self.policy = policy["tail"]
            self.code = self.layers.state_dict()
        if adapter:
            source = load_checkpoint(adapter)
            code_layers = adapter_layers(
                self.model, source, parent, self.tok, load_spans=not router
            )
            if router and len(code_layers) != len(self.layers):
                raise ValueError("Mismatched adapter depths")
            self.model.column_aliases = source["meta"].get("column_aliases", False)
            self.layers = code_layers
            self.code = source["tail"]
        if router:
            self.layers.load_state_dict(self.policy, assign=True)
        if router or adapter:
            self.layers.load_state_dict(self.code, assign=True)

        if tool_head:
            self.policy = Selector(tool_head, checkpoint, self.tok)

    def generate(self, req, policy=False):
        if isinstance(self.policy, Selector):
            if policy:
                return json.dumps(self.policy.action(req["prompt"]))
        elif self.policy:
            self.layers.load_state_dict(
                self.policy if policy else self.code, assign=True
            )
        elif policy:
            raise ValueError("No tool-selection adapter loaded")
        return complete(self.model, self.tok, req, require_stop=True)


class ParentAnalyst:
    """Serve the immutable parent synchronously, never from a training thread pool."""

    policy = None

    def __init__(self, model, tok, depth):
        # The trainer replaces these modules with private trainable copies.
        self.layers = list(model.blocks[-depth:])
        self.norm = model.norm
        self.model = model
        self.tok = tok

    @torch.no_grad()
    def generate(self, req):
        model = self.model
        start = len(model.blocks) - len(self.layers)
        current = list(model.blocks[start:])
        norm = model.norm
        with torch.random.fork_rng(devices=[]):
            try:
                for i, layer in enumerate(self.layers, start):
                    model.blocks[i] = layer
                model.norm = self.norm
                return complete(model, self.tok, req, require_stop=True)
            finally:
                for i, layer in enumerate(current, start):
                    model.blocks[i] = layer
                model.norm = norm


def unique(items):
    data = dict(items)
    if len(data) != len(items):
        raise ValueError("Duplicate JSON keys")
    return data


def parse(text):
    if not isinstance(text, str):
        raise ValueError("Expected JSON text")
    return json.loads(text, object_pairs_hook=unique)


def select(text, generate):
    request, fields = route_input(text)
    answer = generate(dict(request, max_new_tokens=48), policy=True)
    try:
        action = parse(answer)
    except (ValueError, RecursionError):
        return decision("clarify")
    if action in (decision("python"), decision("describe_dataset")):
        return action
    if len(fields) == 1 and action in [
        decision(label) for label in OPERATIONS.values()
    ]:
        action["arguments"]["column"] = fields["field1"]
        return action
    return decision("clarify")


def request_mode(text):
    """Limit which action the router may propose. Never infer a statistic."""
    plain = re.sub(r"`[^`]*`", " ", text.lower())
    if re.search(r"\b(python|script|stdin)\b", plain):
        return "python"
    # A full set of records is a noun, not an instruction to edit a value.
    plain = re.sub(r"\b(full|entire|whole) set of\b", r"\1", plain)
    plain = re.sub(r"\b(in|from) (this|the) export\b", r"\1 \2 file", plain)
    if is_edit(plain) or re.search(
        r"[<>=%]|\b\d+|\b(above|below|under|over(?!\s+(?:all|every|the (?:whole|entire|full)))|"
        r"chart|plot|graph|sort|rank|"
        r"ascending|descending|conditions?|where|if|only|except|excluding|filter|filtered)\b",
        plain,
    ):
        return "clarify"
    if re.search(
        r"\b(schema|columns|fields|column names|field names|structure|"
        r"describe (?:the |this |my )?dataset)\b",
        plain,
    ) or ("`" not in text and re.search(r"\b(row count|how many rows)\b", plain)):
        words = set(re.findall("[a-z]+", plain))
        if "`" in text or any(terms & words for terms in CUES.values()):
            return "clarify"
        return "describe_dataset"
    return "aggregate_column"


# A whole-column aggregate cannot identify a record or process a subset,
# transformed values, an additional statistic, or a time window. These are
# vetoes, not extra labels: the router still has to propose the operation.
_UNSUPPORTED_CALCULATION = re.compile(
    r"[+*/&]|\b(?:within|during|since|until|between|outside|ignoring|including|"
    r"matching|disregarding|include|exclude|omit|skip|each|separately|split|breakdown|"
    r"unless|despite|having|treat(?:ing|ed)?|consider(?:ing|ed)?|interpret(?:ing|ed)?|provided|"
    r"restricted|limited|assuming|assume|otherwise|either|or|whichever|"
    r"and|then|with(?!\s+(?:missing|null|negative)\b)|list|"
    r"that (?:are|is|was|were|have|has|had|match|do|did)|"
    r"cancell?ed|completed|paid|unpaid|active|inactive|approved|pending|discounted|"
    r"tagged|marked|labell?ed|containing|belonging|ranked|"
    r"adjust|adjusted|convert(?:ed)?|conversion|transform(?:ed|ation)?|square root|"
    r"log|logarithm(?:ic)?|uppercased?|lowercased?|distribution|visual|"
    r"versus|vs|minus|plus|less|net of|other than|together with|along with|"
    r"absolute|weighted|geometric|harmonic|trimmed|moving|running|rolling|cumulative|"
    r"squared|rounded|rounding|deviation|variance|ratio|share of|"
    r"(?:daily|weekly|monthly|quarterly|yearly|annual) (?:sums?|totals?|averages?|means?)|"
    r"sentiment|comments?|feedback|responses?|reviews?|opinions?|replies|"
    r"changes|differences?|deltas?|returns? on|growth rate|increases?|decreases?|"
    r"this (?:week|month|year|quarter)|"
    r"yesterday|today|last|previous|recent|latest|q[1-4]|to date|to-date|"
    r"who|whose|which(?!\s+(?:is|was)\b))\b",
    re.I,
)
# Also "`price` of premium items": a noun phrase after the column is a subset.
_SCOPE = re.compile(
    r"\b(?:among|at|for|in|from|across|on|over)\s+|"
    r"(?<=``)(?:\s+(?:values?|entries|amounts?|numbers?|figures?|readings?))?\s+of\s+",
    re.I,
)
_GLOBAL = re.compile(
    r"(?:`|(?:(?:all|every)(?: of)? )?(?:(?:this|the|our|that) )?"
    r"(?:(?:all|whole|entire|full) )?(?:(?:supplied|provided|attached|input) )?"
    r"(?:data|dataset|table|input|spreadsheet|file|report|batch|ledger|column|series|"
    r"records?|entries|rows?|values)\b|"
    r"(?:this|the|our) (?:[a-z]+ ){1,3}(?:dataset|table|spreadsheet|file|ledger)\b|"
    r"(?:all|every) [a-z]+ (?:listed|shown|in the (?:table|file|dataset))(?=$|[.,?!:;])|"
    r"all (?:the )?(?:transactions|invoices|orders|shipments|sales|customers|accounts|"
    r"tickets|bookings|payments|events|deliveries|subscriptions|observations)(?=$|[.,?!:;])|"
    r"every (?:transaction|invoice|order|payment|ticket|observation)(?=$|[.,?!:;]))"
)
# A reporting purpose does not restrict the rows. Require a clause boundary:
# "for my report, ..." is not the same as "for my report's retail segment".
_PURPOSE = re.compile(
    r"\bfor (?:(?:a|an|our|the|my|this) )?"
    r"(?:(?:weekly|monthly|quarterly|annual|board|management) )?"
    r"(?:report|reporting|dashboard|audit|review|presentation)(?=$|[.,?!:;])"
)


def whole_column(text, field):
    # Preserve the position of the column but not its words, e.g. `last_month`.
    plain = " ".join(text.replace(f"`{field}`", "``").lower().split())
    plain = _PURPOSE.sub("", plain)
    plain = re.sub(r"\b(in|from) (this|the) export\b", r"\1 \2 file", plain)
    # Keep conditional 'provided' blocked, including 'provided data is ...'.
    plain = re.sub(
        r"\b(the|this|entire|full|all) provided (?=data|file|table|rows|records|input)",
        r"\1 supplied ",
        plain,
    )
    plain = re.sub(r"\b(full|entire|whole) set of\b", r"\1", plain)
    plain = re.sub(
        r"\bthat are (missing|null|negative)(?=$|[.?!]| in ``)", r"\1", plain
    )
    if _UNSUPPORTED_CALCULATION.search(plain) or re.search(
        r"\bshow\b.*\b(?:with|that|used|contribute)\b", plain, re.I
    ):
        return False
    plain = re.sub(r"\bon average\b", "average", plain, flags=re.I)
    return all(_GLOBAL.match(plain, m.end()) for m in _SCOPE.finditer(plain))


def valid_arguments(text, name, args):
    if name == "describe_dataset":
        return args == {}
    _, fields = route_input(text)
    operation = args.get("operation")
    if (
        len(fields) != 1
        or operation not in OPERATIONS.values()
        or args != dict(operation=operation, column=fields["field1"])
    ):
        return False
    # A second, malformed column must not silently disappear during binding.
    plain = text.replace(f"`{fields['field1']}`", " ")
    if "`" in plain or not whole_column(text, fields["field1"]):
        return False
    if operation in ("negative", "distinct", "missing") and not re.search(
        r"\b(count|many|number|often)\b", plain, re.I
    ):
        return False
    return supported(text, dict(name=name, arguments=args))["name"] == name


def from_script(text, generate):
    """Translate only a complete allowed Python program. Never evaluate its AST.

    Explicit requests for code and schema inspection are host-side modes.
    The model selects the aggregate, not a keyword mapping from the user text.
    """
    mode = request_mode(text)
    if mode != "aggregate_column":
        return decision(mode)
    bound, fields = route_input(text)
    if len(fields) != 1 or len(text) > 1200:
        return decision("clarify")
    prompt = (
        bound["prompt"].removeprefix(ROUTE)
        + " Read a nonempty JSON array of records from stdin and print the result as JSON."
    )
    code = generate(dict(mode="prompt", prompt=prompt, max_new_tokens=128))
    try:
        operation = single_statistic(ast.parse(code), "field1")
    except (SyntaxError, ValueError, RecursionError):
        return decision("clarify")
    if operation:
        return dict(
            name="aggregate_column",
            arguments=dict(column=fields["field1"], operation=operation),
        )
    return decision("clarify")


def tool_names(tools):
    if not isinstance(tools, list):
        raise ValueError("Expected a list of tools")
    names = set()
    for item in tools:
        if item["type"] != "function":
            raise ValueError("Only function tools are supported")
        fn = item["function"]
        name = fn["name"]
        params = fn["parameters"]
        if name not in TOOLS or name in names:
            raise ValueError("Use the analytics preset only")
        fields = params["properties"]
        expected = {"column", "operation"} if name == "aggregate_column" else set()
        if (
            params["type"] != "object"
            or set(fields) != expected
            or set(params.get("required", [])) != expected
            or params.get("additionalProperties") is not False
        ):
            raise ValueError("Unexpected tool schema")
        if expected and (
            any(fields[k]["type"] != "string" for k in expected)
            or set(fields["operation"]["enum"]) != set(OPERATIONS.values())
        ):
            raise ValueError("Unexpected operation schema")
        names.add(name)
    if names and names != set(TOOLS):
        raise ValueError("Offer both analytics tools or neither")
    return names


def render_result(turns, names):
    # Preserve the exact host result. Never ask a generative model to retype
    # an amount, nor treat untrusted values as a new user instruction.
    question, assistant, result = turns
    if assistant["role"] != "assistant" or result["role"] != "tool":
        raise ValueError("Expected one tool result")
    (call,) = assistant["tool_calls"]
    fn = call["function"]
    name = fn["name"]
    args = parse(fn["arguments"])
    if (
        not isinstance(call["id"], str)
        or not call["id"]
        or not isinstance(args, dict)
        or call["id"] != result["tool_call_id"]
        or call["type"] != "function"
        or name not in names
    ):
        raise ValueError("Tool/result mismatch")
    data = parse(result["content"])
    if not isinstance(data, dict):
        raise ValueError("Expected a result object")
    text = question["content"]
    if name != request_mode(text) or not valid_arguments(text, name, args):
        raise ValueError("Tool result does not match the request")
    if set(data) == {"error"} and data["error"] in (
        "unknown column",
        "non-numeric column",
        "no numeric values",
        "unsafe numeric range",
    ):
        return "Tool error: " + data["error"] + "."
    if name == "aggregate_column":
        if (
            set(data) != {"value"}
            or type(data["value"]) not in (int, float)
            or not math.isfinite(data["value"])
            or abs(data["value"]) > 2**53 - 1
            or (
                args["operation"] in ("distinct", "missing", "negative")
                and (type(data["value"]) is not int or data["value"] < 0)
            )
        ):
            raise ValueError("Invalid aggregate")
        return json.dumps({**args, **data}, allow_nan=False)
    if (
        set(data) != {"columns", "rows"}
        or type(data["rows"]) is not int
        or data["rows"] < 0
        or not isinstance(data["columns"], list)
        or not all(isinstance(x, str) for x in data["columns"])
        or len(set(data["columns"])) != len(data["columns"])
    ):
        raise ValueError("Invalid dataset description")
    return json.dumps(data)


def chat(body, generate, choose=select):
    if (
        body["model"] != MODEL
        or body.get("stream") is not True
        or body.get("tool_choice", "auto") not in ("auto", "none")
    ):
        raise ValueError(
            "Expected streaming python-analyst request with automatic or disabled tools"
        )
    names = tool_names(body.get("tools", []))
    turns = body["messages"]
    if not isinstance(turns, list) or not turns:
        raise ValueError("Missing messages")
    if turns[0]["role"] == "system":
        if turns[0]["content"] != SYSTEM:
            raise ValueError("Use the compact analytics system prompt")
        turns = turns[1:]
    # The local client annotates the first user turn and adds a progress note
    # after the tool. Match only this preset's two-turn bookkeeping; do not
    # silently drop user text, extra instructions or unsupported history.
    if len(turns) == 4 and turns[-1] == dict(
        role="user", content="[Run limits: 1 of 2 turns used.]"
    ):
        turns = turns[:-1]
    if len(turns) not in (1, 3) or turns[0]["role"] != "user":
        raise ValueError("Start a new run per question")
    text = turns[0]["content"]
    if (
        isinstance(text, list)
        and len(text) == 2
        and text[0]["type"] == "text"
        and text[1]
        == dict(
            type="text",
            text="<system-reminder>\nRun limits: 2 turns. Use what the task needs; the limit is a backstop, not a target.\n</system-reminder>",
        )
    ):
        text = text[0]["text"]
        turns = [dict(role="user", content=text), *turns[1:]]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Text question required")
    if len(turns) == 3:
        if body.get("tool_choice") == "none":
            raise ValueError("Unexpected tool result")
        return dict(content=render_result(turns, names))
    cap = body.get("max_tokens", 256)
    if type(cap) is not int or cap < 1:
        raise ValueError("Invalid output limit")
    if names and body.get("tool_choice") != "none":
        mode = request_mode(text)
        if mode == "clarify":
            return dict(content=CLARIFY)
        choice = choose(text, generate)
        if choice["name"] != mode:
            return dict(content=CLARIFY)
        if mode in names:
            if not valid_arguments(text, mode, choice["arguments"]):
                return dict(content=CLARIFY)
            fn = dict(name=mode, arguments=json.dumps(choice["arguments"]))
            call = dict(
                index=0, id="call_" + uuid.uuid4().hex, type="function", function=fn
            )
            return dict(tool_calls=[call])
    code = generate(dict(mode="prompt", prompt=text, max_new_tokens=min(cap, 384)))
    return dict(content=code if valid_program(code, text) else CODE_REJECTED)


def stream(delta):
    chunk = dict(
        id="chatcmpl-" + uuid.uuid4().hex, object="chat.completion.chunk", model=MODEL
    )
    finish = "tool_calls" if "tool_calls" in delta else "stop"
    for value, reason in [(dict(role="assistant", **delta), None), ({}, finish)]:
        chunk["choices"] = [dict(index=0, delta=value, finish_reason=reason)]
        yield ("data: " + json.dumps(chunk) + "\n\n").encode()
    yield b"data: [DONE]\n\n"


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        if (
            self.headers.get("Origin")
            or self.headers.get_content_type() != "application/json"
        ):
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= LIMIT:
                raise ValueError("Invalid request size")
            delta = chat(
                parse(self.rfile.read(size).decode()),
                self.server.analyst.generate,
                select if self.server.analyst.policy else from_script,
            )
        except (
            ValueError,
            TypeError,
            IndexError,
            KeyError,
            AttributeError,
            RecursionError,
            OverflowError,
        ):
            self.send_error(400, "Invalid or unsupported analytics request")
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        for part in stream(delta):
            self.wfile.write(part)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    routing = parser.add_mutually_exclusive_group()
    routing.add_argument(
        "--tool-head", type=Path, help="Use a separate embedding classifier for routing"
    )
    routing.add_argument(
        "--router",
        type=Path,
        help="Optional separately trained decision tail, instead of Python AST translation",
    )
    for key in ("checkpoint", "tokenizer"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--port", type=int, default=8137)
    args = parser.parse_args()
    torch.set_num_threads(min(3, torch.get_num_threads()))
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.analyst = Analyst(
            args.checkpoint, args.tokenizer, args.router, args.adapter, args.tool_head
        )
        print(f"Listening on http://127.0.0.1:{server.server_port}/v1", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
