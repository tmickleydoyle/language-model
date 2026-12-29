import json
from types import SimpleNamespace

import pytest

from scripts import serve_analyst as api
from scripts.prepare_tool_calls import decision


def tools():
    operations = list(api.OPERATIONS.values())
    specs = []
    for name in api.TOOLS:
        props = {}
        if name == "aggregate_column":
            props = dict(
                column=dict(type="string"),
                operation=dict(type="string", enum=operations),
            )
        schema = dict(
            type="object",
            properties=props,
            required=list(props),
            additionalProperties=False,
        )
        specs.append(dict(type="function", function=dict(name=name, parameters=schema)))
    return specs


def request():
    prompt = "What is the average " + chr(96) + "order_price" + chr(96) + "?"
    return dict(
        stream=True,
        model=api.MODEL,
        tools=tools(),
        messages=[
            dict(role="system", content=api.SYSTEM),
            dict(role="user", content=prompt),
        ],
    )


def test_validated_function_and_result_round_trip():
    body = request()

    def answer(req, policy):
        assert policy and "order_price" not in req["prompt"]
        return json.dumps(decision("mean"))

    delta = api.chat(body, answer)
    (call,) = delta["tool_calls"]
    args = json.loads(call["function"]["arguments"])
    assert args == dict(operation="mean", column="order_price")
    frames = list(api.stream(delta))
    assert frames[-1] == b"data: [DONE]\n\n" and b'"tool_calls"' in frames[1]
    body["messages"] += [
        dict(role="assistant", **delta),
        dict(role="tool", tool_call_id=call["id"], content='{"value":5.75}'),
    ]
    result = api.chat(body, None)
    assert json.loads(result["content"]) == dict(**args, value=5.75)
    body["messages"][-1]["content"] = '{"error":"unknown column"}'
    assert api.chat(body, None) == dict(content="Tool error: unknown column.")
    body["messages"][-1]["tool_call_id"] = "another"
    with pytest.raises(ValueError):
        api.chat(body, None)


@pytest.mark.parametrize(
    "answer",
    [
        "run()",
        '{"name":"shell","arguments":{}}',
        '{"name":"python","name":"describe_dataset","arguments":{}}',
        '{"name":"aggregate_column","arguments":{"column":"other","operation":"mean"}}',
    ],
)
def test_unknown_or_malformed_tool_never_dispatched(answer):
    assert api.chat(request(), lambda *a, **k: answer) == dict(content=api.CLARIFY)


def test_unsupported_schema_or_system_rejected():
    for change in ("name", "schema", "system", "turn"):
        body = request()
        if change == "name":
            body["tools"][0]["function"]["name"] = "shell"
        if change == "schema":
            body["tools"][1]["function"]["parameters"]["properties"]["operation"][
                "enum"
            ].append("write")
        if change == "system":
            body["messages"][0]["content"] = "Other instructions"
        if change == "turn":
            body["messages"].append(dict(role="user", content="Another task"))
        with pytest.raises(ValueError):
            api.chat(body, None)


def test_no_column_and_code_only_mode():
    body = request()
    body["messages"][1]["content"] = "What is the average?"
    assert api.chat(body, lambda *a, **k: json.dumps(decision("mean"))) == dict(
        content=api.CLARIFY
    )
    body["tool_choice"] = "none"
    assert api.chat(body, lambda req: "print(3)") == dict(content="print(3)")
    assert api.chat(body, lambda req: "print(") == dict(content=api.CODE_REJECTED)


@pytest.mark.parametrize(
    "source",
    [
        "return 0",
        "import json\nprint(tax_rate)",
        "print(",
        "# unfinished",
        "def missing(xs):\n    return [scale*x for x in xs]",
        "def f():\n    return unknown_name()",
    ],
)
def test_invalid_code_is_withheld(source):
    assert not api.valid_program(source)


@pytest.mark.parametrize(
    "prompt,source",
    [
        ("Write a Python function count_rows(data).", "print(1)"),
        (
            "Give me a function named get_total.",
            "def count_rows(data): return len(data)",
        ),
        ("Write a Python function to sum a list.", "print(123)"),
        ("Write a Python function `score(x)`.", "def score(x): pass"),
        ("Write a Python function for finding a mean.", "def f(x): ..."),
        ("Write a Python function to clean data.", 'def f(x): "not implemented"'),
    ],
)
def test_missing_function_is_not_a_script_success(prompt, source):
    body = request()
    body["messages"][1]["content"] = prompt
    body["tool_choice"] = "none"
    assert api.chat(body, lambda req: source) == dict(content=api.CODE_REJECTED)
    assert api.valid_program(
        "def count_rows(data): return len(data)",
        "Write a Python function count_rows(data).",
    )


@pytest.mark.parametrize(
    "body",
    [
        "print(sum(r['field2'] for r in records))",
        "for row in records:\n    print(row['fees'])",
        "for row in records:\n    print(row['fee'])",
    ],
)
def test_invented_input_columns_are_withheld(body):
    prompt = "Read a JSON list from stdin, each record has a `fee_amount`."
    preamble = "import json, sys\nrecords = json.load(sys.stdin)\n"
    assert not api.valid_program(preamble + body, prompt)
    assert api.valid_program(
        preamble
        + "for r in records:\n    r['adjusted'] = r['fee_amount'] + 1\nprint(records)",
        prompt,
    )
    assert api.valid_program(
        preamble
        + "totals = {'other': 3}\nprint([r['fee_amount'] + totals['other'] for r in records])",
        prompt,
    )


def test_truncated_program_is_not_served_but_remains_available_raw(
    monkeypatch, code_tokenizer
):
    from types import SimpleNamespace

    from scripts import complete_python

    text = "print(1)"
    tokens = code_tokenizer.encode_literal(text)
    monkeypatch.setattr(complete_python, "write", lambda *a: (tokens, None))
    analyst = api.Analyst.__new__(api.Analyst)
    analyst.model = SimpleNamespace(config=SimpleNamespace(block_size=256))
    analyst.policy = None
    analyst.tok = code_tokenizer
    req = dict(
        mode="prompt", prompt="Write a Python script.", max_new_tokens=len(tokens)
    )
    assert complete_python.complete(analyst.model, code_tokenizer, req) == text
    assert analyst.generate(req) == ""
    assert analyst.generate(dict(req, max_new_tokens=len(tokens) + 1)) == text
    tokens.append(code_tokenizer.EOS_TOKEN_ID)
    assert analyst.generate(dict(req, max_new_tokens=len(tokens))) == text


def test_known_single_column_script_must_match_the_requested_metric():
    prompt = "Generate Python to find the median `amount`."
    body = request()
    body["messages"][1]["content"] = prompt
    body["tool_choice"] = "none"
    wrong = "".join(api.parts("numeric", ["amount"], "min(a)"))
    right = "".join(api.parts("numeric", ["amount"], "statistics.median(a)"))
    assert api.chat(body, lambda req: wrong) == dict(content=api.CODE_REJECTED)
    assert api.chat(body, lambda req: right) == dict(content=right)
    assert not api.valid_program(right.replace("amount", "price"), prompt)
    assert api.valid_program(wrong, "Write Python to find the minimum `amount`.")
    assert api.valid_program(wrong, "Use Python to analyze `amount`.")
    assert api.valid_program(wrong)  # Raw compilation is not a metric check.


def test_single_column_count_is_not_a_percentage_or_a_list():
    def script(expression):
        return "".join(api.parts("numeric", ["key"], expression))

    count = "Write Python to count missing `key` values."
    rate = script("100*sum(x is None for x in a)/len(a)")
    assert not api.valid_program(rate, count)
    assert api.valid_program(rate, "Print the percentage of missing `key` values.")
    assert api.valid_program(script("sum(x is None for x in a)"), count)
    assert not api.valid_program(script("dict(a)"), "Print the sum of `key`.")
    assert not api.valid_program(script("sorted(set(a))"), "Count unique `key`.")
    assert not api.valid_program(
        script("[x for x in a if x is not None]"),
        "Count distinct non-null `key` values.",
    )
    assert api.valid_program(script("sorted(set(a))"), "List distinct `key` values.")
    assert api.valid_program(
        "def total(data): return sum(x['key'] for x in data)",
        "Write a Python function total(data) for the sum of `key`.",
    )


def test_explicit_record_condition_is_not_an_unconditional_product():
    text = "Sum `hours` where `team` equals support."
    wrong = "".join(
        api.parts("pair", ["hours", "team"], "sum(x*y for x,y in zip(a,b))")
    )
    assert not api.valid_program(wrong, text)
    assert api.valid_program(
        "import json, sys\nrows = json.load(sys.stdin)\n"
        "print(sum(r['hours'] for r in rows if r['team'] == 'support'))",
        text,
    )


def test_optional_selector_only_handles_decisions(monkeypatch):
    with pytest.raises(ValueError, match="one tool router"):
        api.Analyst(None, None, router="tail", tool_head="head")
    analyst = api.Analyst.__new__(api.Analyst)
    analyst.policy = api.Selector.__new__(api.Selector)
    analyst.model = analyst.tok = None
    monkeypatch.setattr(analyst.policy, "predict", lambda text: ("median", 0.9))
    monkeypatch.setattr(api, "complete", lambda *a, **k: "print(2)")
    body = request()
    body["messages"][1]["content"] = "Median of `price`?"
    (call,) = api.chat(body, analyst.generate)["tool_calls"]
    assert json.loads(call["function"]["arguments"]) == dict(
        operation="median", column="price"
    )
    body["messages"][1]["content"] = "Median of `price` for repeat customers?"
    assert api.chat(body, analyst.generate) == dict(content=api.CLARIFY)
    body["tool_choice"] = "none"
    assert api.chat(body, analyst.generate) == dict(content="print(2)")


def test_valid_code_is_not_executed_or_edited():
    source = (
        "import json\nprint(json.dumps([x for x in range(2)]))\nraise AssertionError()"
    )
    body = request()
    body["tools"] = []
    assert api.chat(body, lambda r: source) == dict(content=source)
    assert api.valid_program("def f(xs):\n    return [x for x in xs if x]")


@pytest.mark.parametrize(
    "args,result",
    [
        (dict(operation="sum", column="order_price"), dict(value=5)),
        (dict(operation="mean", column="wrong"), dict(value=5)),
        (dict(operation="mean", column="order_price"), dict(value=True)),
        (dict(operation="mean", column="order_price"), dict(value=2**53)),
        (dict(operation="mean", column="order_price"), dict(value=float("inf"))),
    ],
)
def test_stale_or_invalid_tool_result_rejected(args, result):
    body = request()
    fn = dict(name="aggregate_column", arguments=json.dumps(args))
    call = dict(id="abc", type="function", function=fn)
    body["messages"] += [
        dict(role="assistant", tool_calls=[call]),
        dict(role="tool", tool_call_id="abc", content=json.dumps(result)),
    ]
    with pytest.raises(ValueError):
        api.chat(body, None)


@pytest.mark.parametrize(
    "text, label",
    [
        ("Show the average `cost`.", "describe_dataset"),
        ("Show the average `cost`.", "python"),
        ("Show the average `cost` using Python.", "mean"),
        ("Write a script to find the maximum `load`.", "max"),
        ("Generate Python to print the schema.", "describe_dataset"),
        ("List fields and sum `shipping`.", "sum"),
        ("List fields and sum `shipping`.", "describe_dataset"),
        ("Find the total `gross` minus `return cost`.", "sum"),
        ("Show the median `age` >= 18.", "median"),
        ("Plot the average `earnings`.", "mean"),
        ("List every unique `style`.", "distinct"),
        ("Show negative `refund` entries.", "negative"),
        ("Show the highest `price` values in descending order.", "max"),
        ("Sum `price` under these conditions.", "sum"),
        ("Calculate the sum of `revenue` for returning clients.", "sum"),
        ("Compute the mean `charge` unless staff discounts apply.", "mean"),
        ("What is the mean `price` of premium items?", "mean"),
        ("Sum `value` for the entire west division.", "sum"),
        ("For my report, mean `sales` from the London branch.", "mean"),
        ("Show the average `cost` in the entire month.", "mean"),
        ("Average `cost` using every row tagged express.", "mean"),
        ("Count missing `sku` across all rows containing rebates.", "missing"),
        ("How many `fees` are negative in records marked cleared?", "negative"),
        ("Compute the mean `fee` of entries belonging to VIPs.", "mean"),
        ("Count `tickets` that are missing since Saturday.", "missing"),
        ("Sum `hours` in the file labelled final.", "sum"),
        ("How many distinct `items` are in the discounted orders table?", "distinct"),
        ("Sum `area` across all of the premium rows.", "sum"),
        ("Sum `hours` provided the supervisor signed off.", "sum"),
        ("How many missing `tags` despite having a manager?", "missing"),
        ("Count missing `tags` treating empty strings as null.", "missing"),
        ("Report maximum `debit` over all items listed having a receipt.", "max"),
        ("Sum `credit` across all disputed amounts shown.", "sum"),
        ("Count missing `names` provided data is valid.", "missing"),
        ("How often are `credits` missing when blanks count as null?", "missing"),
        ("Set `score` to its mean for the whole file.", "mean"),
        ("Sum `cents` across all overdue invoices.", "sum"),
        ("Calculate average `cost` across all orders shipped abroad.", "mean"),
        ("For our report on the west region, sum `units`.", "sum"),
        ("Average `fee` in the provided data if verified.", "mean"),
        ("Count rows that are missing `account` for priority cases.", "missing"),
        ("Total `sales` at the downtown branch.", "sum"),
        ("Sum the `amount` values that are overdue.", "sum"),
        ("Maximum `load` values of the night shift?", "max"),
        ("Count negative `balance` entries limited to partners.", "negative"),
        ("Report the minimum `delay` or deadline, whichever is later.", "min"),
        ("Taking the median of `duration`, assuming blanks are zero.", "median"),
        ("Give the mean `due` among open contracts.", "mean"),
        ("Minimum `debt` in the retail segment?", "min"),
        ("Return the average `units` since launch.", "mean"),
        ("Report the median of `forecast` during Q1.", "median"),
        ("Sum `volume` from approved stores.", "sum"),
        ("What is the weighted mean of `fill_rate`?", "mean"),
        ("Compute the median absolute deviation of `net_flow`.", "median"),
        ("Get the minimum `expense` ignoring refunds.", "min"),
        ("Whose order has the maximum `expense`?", "max"),
        ("Which site recorded the highest `overtime`?", "max"),
        ("Find the total `revenue` less deductions.", "sum"),
        ("Give me the total `revenue` + charges.", "sum"),
        ("For priority accounts, report the mean `sales`.", "mean"),
        ("What is the rolling mean of `leads`?", "mean"),
        ("What is the median of monthly totals for `sales`?", "median"),
        ("Count negative `ratings` responses.", "negative"),
        ("Count negative reviews in `feedback`.", "negative"),
        ("Export the median `weight` to a file.", "median"),
        ("Average `cost` across every invoice awaiting verification.", "mean"),
        (
            "Median of the month-to-month changes in `sales` over the entire series?",
            "median",
        ),
        ("How large is the maximum consecutive difference in `beds`?", "max"),
        ("Report average `items` over ten boxes.", "mean"),
        ("Give a total of `sales` separately for each office.", "sum"),
        ("Please sum `tax` for all paid invoices.", "sum"),
        ("Count missing `score` values on Monday.", "missing"),
        ("What is this quarter's total `revenue`?", "sum"),
        ("Show the employees with the minimum `pay`.", "min"),
        ("Total `cost` and the number of rows, please.", "sum"),
        ("Get the average of the log of `pay`.", "mean"),
        ("How many distinct `codes` after uppercase conversion?", "distinct"),
        ("How many rows where town is Boston?", "describe_dataset"),
    ],
)
def test_wrong_action_is_vetoed_on_both_turns(text, label):
    body = request()
    body["messages"][1]["content"] = text
    action = decision(label)

    def proposal(req, policy):
        assert policy
        return json.dumps(action)

    assert api.chat(body, proposal) == dict(content=api.CLARIFY)
    if label == "python":
        return
    args = action["arguments"]
    if args:
        args["column"] = api.route_input(text)[1]["field1"]
    fn = dict(name=action["name"], arguments=json.dumps(args))
    call = dict(type="function", id="stale", function=fn)
    data = dict(value=12) if args else dict(rows=12, columns=["cost"])
    body["messages"] += [
        dict(role="assistant", tool_calls=[call]),
        dict(role="tool", tool_call_id="stale", content=json.dumps(data)),
    ]
    with pytest.raises(ValueError):
        api.chat(body, None)


def test_schema_result_and_explicit_python_are_not_interchangeable():
    body = request()
    body["messages"][1]["content"] = "List the fields in this dataset."
    delta = api.chat(body, lambda req, policy: json.dumps(decision("describe_dataset")))
    (call,) = delta["tool_calls"]
    data = dict(rows=3, columns=["cost", "shop"])
    body["messages"] += [
        dict(role="assistant", **delta),
        dict(role="tool", tool_call_id=call["id"], content=json.dumps(data)),
    ]
    assert json.loads(api.chat(body, None)["content"]) == data
    body = request()
    body["messages"][1]["content"] = "Write a Python script to show the fields."

    def generate(req, policy=False):
        return json.dumps(decision("python")) if policy else "print(1)"

    assert api.chat(body, generate) == dict(content="print(1)")


def test_counting_negative_rows_is_not_schema_inspection():
    body = request()
    body["messages"][1]["content"] = "How many rows have negative `tax`?"
    out = api.chat(body, lambda req, policy: json.dumps(decision("negative")))
    (call,) = out["tool_calls"]
    assert json.loads(call["function"]["arguments"]) == dict(
        column="tax", operation="negative"
    )


@pytest.mark.parametrize(
    "text,label,field",
    [
        ("What is the average `weighted`?", "mean", "weighted"),
        ("Find the lowest `amount` in this export.", "min", "amount"),
        ("Total `amount` across every invoice.", "sum", "amount"),
        ("Average `delay` across all tickets?", "mean", "delay"),
        ("On average what is `cost`?", "mean", "cost"),
        ("Show the minimum `cost` in this report.", "min", "cost"),
        ("What is the total of `amount`?", "sum", "amount"),
        ("How many of the `code` values are missing?", "missing", "code"),
        ("Sum the `fee` values of this table.", "sum", "fee"),
        ("Count rows with missing `due` in this table.", "missing", "due"),
        ("How many `open` entries are negative?", "negative", "open"),
        ("Please sum `credits` for the whole file.", "sum", "credits"),
        ("Calculate mean `n` across all of the input rows.", "mean", "n"),
        ("For my report, show the median `age`.", "median", "age"),
        ("What is the maximum of `pay` for our dashboard?", "max", "pay"),
        ("How many `cases` are negative in the entire input?", "negative", "cases"),
        ("What is the lowest `rate` across all the supplied rows?", "min", "rate"),
        ("Count `orders` that are missing.", "missing", "orders"),
        ("Report the total `fees` for the supplied data.", "sum", "fees"),
        ("For the quarterly review, sum `cost`.", "sum", "cost"),
        ("Find the maximum of `age` in the provided data.", "max", "age"),
        ("Count entries that are missing in `grade`.", "missing", "grade"),
        ("Find the largest `amount` over the full ledger.", "max", "amount"),
        ("What is the lowest `differences`?", "min", "differences"),
        ("Across every item listed, what is the mean `weight`?", "mean", "weight"),
        ("Minimum `monthly_cost` for all orders in the file?", "min", "monthly_cost"),
        ("Median `fee` over the full set of entries.", "median", "fee"),
        ("Sum `tax` across all invoices.", "sum", "tax"),
        ("What is the average `fee` over all transactions?", "mean", "fee"),
        (
            "In the supplied file, how many `ratings` are negative?",
            "negative",
            "ratings",
        ),
        (
            "We imported store transactions. Find the grand total of `drawer_cents`.",
            "sum",
            "drawer_cents",
        ),
        ("Across all rows, count negative `gross` values.", "negative", "gross"),
        ("Find the largest value recorded in `q4`.", "max", "q4"),
        ("In this spreadsheet, how many nulls are in `period`?", "missing", "period"),
        ("What is the mean over all entries in `fee`?", "mean", "fee"),
        ("Get the median `payment` for this dataset.", "median", "payment"),
    ],
)
def test_whole_column_tools_accept_direct_requests(text, label, field):
    body = request()
    body["messages"][1]["content"] = text
    reply = api.chat(body, lambda req, policy: json.dumps(decision(label)))
    (call,) = reply["tool_calls"]
    assert json.loads(call["function"]["arguments"]) == dict(
        column=field, operation=label
    )


def test_marked_column_is_not_an_instruction():
    body = request()
    body["messages"][1]["content"] = "Calculate the average `python`."
    code = "".join(api.parts("numbers", ["field1"], "sum(a) / len(a)"))
    for choose, answer in [
        (api.select, json.dumps(decision("mean"))),
        (api.from_script, code),
    ]:
        out = api.chat(body, lambda req, answer=answer, **kwargs: answer, choose)
        (call,) = out["tool_calls"]
        assert json.loads(call["function"]["arguments"]) == dict(
            column="python", operation="mean"
        )


def test_frozen_model_translation_never_runs_source():
    prompt = request()["messages"][1]["content"]
    code = "".join(api.parts("numbers", ["field1"], "max(a)"))
    # The program, not the wording, determines the proposed statistic.
    action = api.from_script(prompt, lambda req: code)
    assert action == dict(
        name="aggregate_column", arguments=dict(column="order_price", operation="max")
    )
    for source in [
        code + "raise AssertionError()",
        code.replace("field1", "field2"),
        code.replace("max(a)", "a[0]"),
        "bad(",
    ]:
        assert api.from_script(prompt, lambda req, source=source: source) == decision(
            "clarify"
        )
    assert api.from_script("List the columns", None) == decision("describe_dataset")
    assert api.from_script("Write a Python script", None) == decision("python")
    assert api.from_script("Delete " + prompt, None) == decision("clarify")


def test_operation_veto_never_relabels_or_uses_column_names():
    proposed = decision("sum")
    for text in [
        "What is the mean?",
        "Sum by store",
        "Sum except zeros",
        "Compare total and median",
        "What about " + chr(96) + "sum" + chr(96) + "?",
    ]:
        assert api.supported(text, proposed) == decision("clarify")
    assert api.supported("Total the costs.", proposed) == proposed
    assert api.chat(request(), lambda *a, **kw: json.dumps(proposed)) == dict(
        content=api.CLARIFY
    )


@pytest.mark.parametrize(
    "action",
    [
        "Replace",
        "Impute",
        "Clear",
        "Delete",
        "Fill",
        "Overwrite",
        "Edit",
        "Save",
        "Update",
    ],
)
def test_edit_requests_are_rejected_before_inference(action):
    body = request()
    body["messages"][1]["content"] = (
        action + " missing data in " + chr(96) + "qty" + chr(96)
    )
    assert api.chat(body, None) == dict(content=api.CLARIFY)


def test_adapter_parent_and_purpose_must_match():
    tail = dict(
        meta=dict(parent="base", tail_only=True, depth=2, tool_prompt=api.ROUTE)
    )
    for purpose, digest in [(None, "base"), (api.ROUTE, "different")]:
        with pytest.raises(ValueError, match="wrong parent"):
            api.adapter_layers(
                SimpleNamespace(blocks=[0, 1]), tail, digest, None, purpose
            )
