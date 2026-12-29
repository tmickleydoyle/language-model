"""Local script practice: no network calls and no generated code execution."""

import hashlib
import io
import json
import random
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from language_model.config import Config
from language_model.model.gpt import IGNORE_INDEX, GPTLanguageModel
from scripts import complete_python as agent
from scripts import distill_analyst as api
from scripts import distill_practice as pro
from scripts import distill_reports as reports
from scripts import prepare_practice as data
from scripts import train_practice as fit


def examples():
    return list(data.series(data.TRAIN[:1], random.Random(7319)))


def test_real_cursor_and_stop_alignment(code_tokenizer):
    t = code_tokenizer
    for sample in examples():
        _, _, prefix, tail, before, middle, after = sample
        assert (
            "json.loads(input())" in prefix and prefix + tail == before + middle + after
        )
        assert middle.strip() and after.strip()
        for request, answer in data.requests(sample):
            ids, labels = fit.encode(dict(request=request, answer=answer), t, 1024)
            prompt, stop = agent.request_ids(t, request, 1024)
            assert ids.tolist() == prompt + t.encode_literal(answer)
            assert labels.tolist() == [IGNORE_INDEX] * (
                len(prompt) - 1
            ) + t.encode_literal(answer) + [stop]


def test_branch_weights_follow_supervised_prefixes_only():
    rows = [
        (None, torch.tensor([IGNORE_INDEX] * n + answer), None)
        for n, answer in enumerate(
            [[5, 7, 8, 0], [5, 7, 0], [5, 7, 0], [5, 9, 0], [4, 9, 0]]
        )
    ]
    weights = fit.branch_weights(rows, range(4), 4.0)
    assert set(weights) == {0, 1, 2, 3}
    torch.testing.assert_close(weights[0], torch.tensor([1, 4, 4, 1]) / 10)
    torch.testing.assert_close(weights[1], torch.tensor([1, 4, 4]) / 9)
    torch.testing.assert_close(weights[2], weights[1])
    torch.testing.assert_close(weights[3], torch.tensor([1, 4, 1]) / 6)


def test_isolated_batches_cover_every_example_once():
    rows = [(range(n), None, None) for n in [101, 117, 129, 130, 143, 142, 988] * 9]

    def order(epoch):
        return fit.batches(rows, range(len(rows)), epoch)

    assert order(1) == order(1) != order(2)
    assert sorted(i for batch in order(1) for i in batch) == list(range(len(rows)))
    for group in order(1):
        assert len(group) <= fit.BATCH
        assert len(group) * max(len(rows[i][0]) for i in group) <= fit.MAX_POSITIONS


def inputs(path, tok, tokenizer_dir):
    cfg = Config(
        vocab_size=tok.vocab_size,
        n_embd=16,
        n_head=2,
        n_kv_head=1,
        n_layer=3,
        ffn_dim=32,
        block_size=512,
        dropout=0.0,
        device="cpu",
    )
    parent = path / "parent.pth"
    model = GPTLanguageModel(cfg)
    fit.save_checkpoint(
        parent,
        dict(
            config=cfg.to_dict(),
            step=4,
            tokenizer=tok.fingerprint,
            model_state_dict=model.state_dict(),
        ),
    )
    splits = {}
    cases = examples()
    for name, subset in [("train", cases[:5]), ("validation", cases[5:7])]:
        f = path / (name + ".jsonl")
        f.write_text(
            "".join(
                json.dumps(dict(request=req, answer=a)) + "\n"
                for sample in subset
                for req, a in data.requests(sample)
            )
        )
        splits[name] = dict(sha256=fit.sha256(f))
    data.write_json(
        path / "source.json", dict(tokenizer=tok.fingerprint, splits=splits)
    )
    return SimpleNamespace(
        parent=parent,
        data=path,
        tokenizer=tokenizer_dir,
        output=path / "run",
        resume=False,
    )


def test_serving_parent_preserves_training_state(
    tmp_path, code_tokenizer, code_tokenizer_dir, monkeypatch
):
    from scripts import serve_analyst

    args = inputs(tmp_path, code_tokenizer, code_tokenizer_dir)
    services = []
    model, _ = fit.load_parent(
        args.parent,
        code_tokenizer,
        depth=2,
        on_parent=lambda *a: services.append(serve_analyst.ParentAnalyst(*a)),
    )
    (service,) = services
    modules = list(model.blocks)
    norm = model.norm
    assert service.model is model and service.norm is not norm
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad], lr=0.2
    )
    norm.weight.sum().backward()
    optimizer.step()
    assert not torch.equal(norm.weight, service.norm.weight)
    req = dict(mode="prefix", prefix="print", max_new_tokens=3)
    state = torch.get_rng_state()
    text = service.generate(req)
    assert torch.equal(state, torch.get_rng_state())
    assert model.norm is norm and list(model.blocks) == modules
    assert model.norm.weight.grad is not None and service.norm.weight.grad is None
    assert service.generate(req) == text

    def failed(m, t, r, *, require_stop):
        assert require_stop
        assert m.norm is service.norm
        assert m.blocks[0] is modules[0] and list(m.blocks[1:]) == service.layers
        assert not any(p.requires_grad for p in m.parameters())
        torch.rand(2)
        raise ValueError("cancelled request")

    monkeypatch.setattr(serve_analyst, "complete", failed)
    with pytest.raises(ValueError, match="cancelled request"):
        service.generate(req)
    assert model.norm is norm and list(model.blocks) == modules
    assert torch.equal(state, torch.get_rng_state())
    assert any(p is norm.weight for p in optimizer.param_groups[0]["params"])


def test_cache_matches_separate_full_forwards(
    tmp_path, code_tokenizer, code_tokenizer_dir
):
    tok = code_tokenizer
    args = inputs(tmp_path, tok, code_tokenizer_dir)
    model, _ = fit.load_parent(args.parent, tok, depth=2)
    rows, splits, n = fit.read_data(tmp_path, tok, 512)
    ram = fit.cache_features(model, rows, n, None, lambda: None)
    assert not (tmp_path / "features.f32").exists()
    cache = fit.cache_features(model, rows, n, tmp_path, lambda: None)
    assert torch.equal(ram, cache)
    group = [0, 1, 2, 4, 6]
    loss = fit.objective(model, rows, group, cache)
    direct = torch.stack(
        [model(rows[i][0][None, :], rows[i][1][None, :])[1] for i in group]
    ).mean()
    torch.testing.assert_close(loss, direct)
    torch.testing.assert_close(fit.objective(model, rows, group, None), direct)
    weights = fit.branch_weights(rows, splits["train"], 5.0)
    expected = []
    for i in reversed(group):
        x, y, _ = rows[i]
        logits, _ = model(x[None, :])
        mask = y != IGNORE_INDEX
        per_token = torch.nn.functional.cross_entropy(
            logits[0, mask], y[mask], reduction="none"
        )
        expected.append(per_token @ weights[i])
    for features in (cache, None):
        weighted = fit.objective(model, rows, group[::-1], features, weights)
        torch.testing.assert_close(weighted, torch.stack(expected).mean())
    loss.backward()
    assert model.blocks[-2].attention.q_proj.weight.grad is not None
    assert model.blocks[0].attention.q_proj.weight.grad is None
    assert len(splits["train"]) == 15
    cache[0, 0] += 1
    with pytest.raises(ValueError, match="cache changed"):
        fit.cache_features(model, rows, n, tmp_path, lambda: None)
    with (args.data / "train.jsonl").open("a") as fp:
        fp.write("changed")
    with pytest.raises(ValueError, match="Changed practice"):
        fit.read_data(tmp_path, tok, 512)


@pytest.mark.parametrize("mode", ["stream", "memory", "file"])
def test_resume_is_identical_and_parent_loads_in_agent(
    tmp_path, code_tokenizer, code_tokenizer_dir, monkeypatch, mode
):
    args = inputs(tmp_path, code_tokenizer, code_tokenizer_dir)
    stream = args.stream = mode == "stream"
    args.memory_cache = mode == "memory"
    if args.memory_cache:
        monkeypatch.setattr(fit.sys, "platform", "darwin")
    if stream or args.memory_cache:
        args.branch_weight = 4.0
    monkeypatch.setattr(fit, "CHUNK_STEPS", 1)
    monkeypatch.setattr(fit, "EPOCHS", 2)
    monkeypatch.setattr(fit.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(
        fit,
        "vm_bytes",
        lambda: {"Pages free": 20 * fit.GIB, "File-backed pages": 0, "Swapouts": 0},
    )
    monkeypatch.setattr(
        fit.shutil, "disk_usage", lambda p: SimpleNamespace(free=50 * fit.GIB)
    )
    before = fit.sha256(args.parent)
    fit.run(args)
    original = fit.load_checkpoint(args.output / "best_model.pth")
    with pytest.raises(FileExistsError):
        fit.run(args)
    args.output = tmp_path / "restart"

    def interrupt(path, state):
        save(path, state)
        if path.name == "latest_tail.pth":
            raise InterruptedError("fixture")

    save = fit.save_checkpoint
    monkeypatch.setattr(fit, "save_checkpoint", interrupt)
    with pytest.raises(InterruptedError):
        fit.run(args)
    monkeypatch.setattr(fit, "save_checkpoint", save)
    args.resume = True
    if stream:
        args.branch_weight = 1.0
        with pytest.raises(ValueError, match="inputs changed"):
            fit.run(args)
        args.branch_weight = 4.0
    fit.run(args)
    result = fit.load_checkpoint(args.output / "best_model.pth")
    assert result["step"] == original["step"]
    assert sum(e["examples"] for e in result["history"]) == (15 if stream else 30)
    assert (args.output / "features.f32").exists() == (mode == "file")
    for k, v in result["model_state_dict"].items():
        assert torch.equal(v, original["model_state_dict"][k])
    assert fit.sha256(args.parent) == before
    cfg = Config.from_dict(result["config"])
    model = agent.mapped_model(cfg, result)
    assert model.lm_head.weight is model.token_embedding.weight
    assert not any(x.is_meta for x in model.buffers())
    assert (
        model.lm_head.weight.data_ptr()
        == result["model_state_dict"]["token_embedding.weight"].data_ptr()
    )
    original_model = GPTLanguageModel(cfg).eval()
    original_model.load_state_dict(original["model_state_dict"])
    req = dict(mode="prefix", prefix="print", max_new_tokens=3)
    assert agent.complete(model, code_tokenizer, req) == agent.complete(
        original_model, code_tokenizer, req
    )
    last = fit.load_checkpoint(args.output / "latest_tail.pth")
    agent.apply_practice_tail(model, result, last)
    assert torch.equal(model.norm.weight, last["tail"][f"{fit.DEPTH}.weight"])
    assert not model.norm.weight.requires_grad
    student, step = fit.load_parent(
        args.output / "best_model.pth",
        code_tokenizer,
        depth=2,
        tail_path=args.output / "latest_tail.pth",
    )
    assert step == last["step"]
    assert (
        student.norm.weight.requires_grad
        and not student.blocks[0].attention.q_proj.weight.requires_grad
    )
    assert torch.equal(student.norm.weight, model.norm.weight)
    assert torch.equal(
        student.blocks[-1].attention.q_proj.weight,
        model.blocks[-1].attention.q_proj.weight,
    )
    with pytest.raises(ValueError, match="same run"):
        agent.apply_practice_tail(
            model, result, dict(last, meta=dict(last["meta"], parent="wrong"))
        )


def test_memory_cache_reserves_room_for_the_model(
    tmp_path, code_tokenizer, code_tokenizer_dir, monkeypatch
):
    args = inputs(tmp_path, code_tokenizer, code_tokenizer_dir)
    args.memory_cache = True
    monkeypatch.setattr(fit.sys, "platform", "darwin")
    monkeypatch.setattr(fit.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(
        fit,
        "vm_bytes",
        lambda: {"Pages free": 12 * fit.GIB, "File-backed pages": 0, "Swapouts": 0},
    )
    with pytest.raises(MemoryError, match="plus the in-memory cache"):
        fit.run(args)
    assert not args.output.exists()
    args.stream = True
    with pytest.raises(ValueError, match="cached training"):
        fit.run(args)


def test_continue_adapter_keeps_parent_and_source_immutable(
    tmp_path, code_tokenizer, code_tokenizer_dir, monkeypatch
):
    args = inputs(tmp_path, code_tokenizer, code_tokenizer_dir)
    args.tail_only = True
    args.epochs = 1
    monkeypatch.setattr(fit.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(
        fit,
        "vm_bytes",
        lambda: {"Pages free": 20 * fit.GIB, "File-backed pages": 0, "Swapouts": 0},
    )
    monkeypatch.setattr(
        fit.shutil, "disk_usage", lambda p: SimpleNamespace(free=50 * fit.GIB)
    )
    fit.run(args)
    args.init_adapter = args.output / "best_tail.pth"
    args.output = tmp_path / "continuation"
    original = fit.load_checkpoint(args.init_adapter)
    hashes = fit.sha256(args.parent), fit.sha256(args.init_adapter)
    train = fit.fit

    def check(model, *rest):
        layers = torch.nn.ModuleList([*model.blocks[-fit.DEPTH :], model.norm])
        assert all(p.requires_grad for p in layers.parameters())
        for key, value in layers.state_dict().items():
            assert torch.equal(value, original["tail"][key])
        train(model, *rest)

    monkeypatch.setattr(fit, "fit", check)
    fit.run(args)
    result = fit.load_checkpoint(args.output / "latest_tail.pth")
    assert result["meta"]["init_adapter"] == hashes[1]
    assert hashes == (fit.sha256(args.parent), fit.sha256(args.init_adapter))
    assert any(
        not torch.equal(value, original["tail"][key])
        for key, value in result["tail"].items()
    )
    args.output = tmp_path / "bad"
    args.init_adapter = tmp_path / "bad.pth"
    for depth in (1, 3):
        state = dict(original, meta=dict(original["meta"], depth=depth))
        fit.save_checkpoint(args.init_adapter, state)
        with pytest.raises(ValueError, match="depth"):
            fit.run(args)
    assert not args.output.exists()


def test_tail_only_uses_one_backbone_for_both_modes(
    tmp_path, code_tokenizer, code_tokenizer_dir, monkeypatch
):
    from scripts import serve_analyst

    args = inputs(tmp_path, code_tokenizer, code_tokenizer_dir)
    args.tail_only = True
    args.serve_parent_port = 0
    args.epochs = 1
    monkeypatch.setattr(fit.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(
        fit,
        "vm_bytes",
        lambda: {"Pages free": 20 * fit.GIB, "File-backed pages": 0, "Swapouts": 0},
    )
    monkeypatch.setattr(
        fit.shutil, "disk_usage", lambda p: SimpleNamespace(free=50 * fit.GIB)
    )
    fit.run(args)
    assert not (args.output / "best_model.pth").exists()
    path = args.output / "best_tail.pth"
    code = fit.load_checkpoint(path)
    assert code["meta"]["tail_only"]
    policy = tmp_path / "tool.pth"
    norm = f"{fit.DEPTH}.weight"
    weights = dict(code["tail"])
    weights[norm] = torch.zeros_like(weights[norm])
    fit.save_checkpoint(
        policy,
        dict(meta=dict(code["meta"], tool_prompt=serve_analyst.ROUTE), tail=weights),
    )
    analyst = serve_analyst.Analyst(args.parent, code_tokenizer_dir, policy, path)
    initial = analyst.model.token_embedding.weight.data_ptr()
    monkeypatch.setattr(
        serve_analyst,
        "complete",
        lambda model, *_, require_stop: model.norm.weight.clone(),
    )
    assert torch.equal(analyst.generate({}, policy=True), weights[norm])
    assert torch.equal(analyst.generate({}), code["tail"][norm])
    assert torch.equal(analyst.generate({}, policy=True), weights[norm])
    assert analyst.model.token_embedding.weight.data_ptr() == initial
    with pytest.raises(ValueError, match="purpose"):
        serve_analyst.Analyst(args.parent, code_tokenizer_dir, path)


def test_reports_volume_and_charge_guard(tmp_path, monkeypatch):
    post = Mock()
    monkeypatch.setattr(api.urllib.request, "urlopen", post)
    jobs = reports.jobs()
    assert (
        len(jobs) == 3072
        and len(
            {(schema, cond[0], op[0]) for schema, pairs in jobs for cond, op in pairs}
        )
        == 49152
    )
    assert (
        len(jobs) * reports.RESERVE + pro.MAX_BATCHES * pro.RESERVE < 5000 * 1_000_000
    )
    with pytest.raises(ValueError):
        reports.generate(tmp_path, 3072, 1900)
    with pytest.raises(ValueError):
        reports.generate(tmp_path, 3073, 4700)
    (tmp_path / "STOP").touch()
    with pytest.raises(InterruptedError):
        reports.generate(tmp_path, 16, 20)
    post.assert_not_called()


def test_mixing_preserves_report_validation_and_checks_digests(tmp_path):
    sources = []
    for name in ("reports", "pro", "practice"):
        folder = tmp_path / name
        folder.mkdir()
        sources.append(folder)
        splits = {}
        for split in ("train", "validation"):
            path = folder / (split + ".jsonl")
            path.write_text(json.dumps(dict(name=name, split=split)) + "\n")
            splits[split] = dict(sha256=fit.sha256(path))
        data.write_json(
            folder / "source.json",
            dict(splits=splits, tokenizer="tokenizer", validation_domains=["test"]),
        )
    mixed = tmp_path / "mixed"
    reports.mix(*sources, mixed)
    assert (mixed / "validation.jsonl").read_bytes() == (
        sources[0] / "validation.jsonl"
    ).read_bytes()
    assert [
        json.loads(line)["name"]
        for line in (mixed / "train.jsonl").read_text().splitlines()
    ] == ["reports", "pro", "practice"]
    with pytest.raises(FileExistsError):
        reports.mix(*sources, mixed)
    (sources[1] / "train.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="Changed training inputs"):
        reports.mix(*sources, tmp_path / "other")


def test_reports_require_both_expressions_and_integrity(tmp_path):
    job = reports.jobs()[0]
    body = reports.request(job)
    digest = hashlib.sha256(json.dumps(body).encode()).hexdigest()
    answers = [
        [i, "What should we print on the monthly report?", p[1], o[1]]
        for i, (p, o) in enumerate(job[1])
    ]
    answers[0][2] = "open('x')"
    answers[1][3] = "sum(v)+1"
    answers[2][1] = "A comment\nimport os"
    response = dict(
        request_sha256=digest,
        model=reports.MODEL,
        finish="stop",
        usage=dict(prompt_tokens=200, completion_tokens=400),
        content=json.dumps(dict(answers=answers)),
    )
    data.write_json(reports.cache_path(tmp_path, 0), response)
    stats = reports.Counter()
    matches = list(reports.samples(tmp_path, 1, stats))
    assert (
        len(matches) == 13
        and stats["predicate"] == stats["result"] == stats["malformed"] == 1
    )
    assert [item[0] for item in matches] == list(range(3, 16))
    for _, schema, _, cond, metric, pred, result in matches:
        reports.verified_script(schema, cond, metric, pred, result)
    with pytest.raises(ValueError, match="Unknown schema"):
        reports.verified_script(("invalid",), cond, metric, pred, result)


def test_every_local_report_form_has_independent_fixtures():
    domain, k, tag, f, other = reports.DOMAINS[0]
    for cond, *preds in reports.filters(f, other, k, tag):
        for metric, *expressions in reports.operations(f, k):
            for p in preds:
                for expr in expressions:
                    reports.verified_script(
                        (domain, f, other, k, tag), cond, metric, p, expr
                    )


def test_approved_variants_preserve_filters_and_literals():
    reference = "sum(row['cost'] > 10 for row in values)"
    assert pro.approved('sum(1 for x in values if x["cost"] > 10)', reference)
    for expr in (
        "sum(row['cost'] >= 10 for row in values)",
        "sum(row['tax'] > 10 for row in values)",
        "sum(row['cost'] > 0 for row in values)",
        "sum(open('file') for row in values)",
    ):
        assert pro.approved(expr, reference) is None
    assert pro.approved("sum(1 for x in values if x)", "sum(values)") is None
    for _, schema, _, expr in pro.tasks()[:30]:
        sample = pro.editor_sample(
            schema, "What result does the report need?", expr, random.Random(73)
        )
        assert sample[2] + sample[3] == sample[4] + sample[5] + sample[6]
        assert sample[5].strip() and sample[6].strip()
        compile(sample[1], "<script>", "exec")
        compile(sample[2] + sample[3], "<completion>", "exec")


def test_paid_requests_are_bounded_and_no_answers_are_sent(tmp_path, monkeypatch):
    post = Mock()
    monkeypatch.setattr(api.urllib.request, "urlopen", post)
    monkeypatch.setenv("DEEPSEEK_API_TOKEN", "fake")
    for count, cap in [(1, 0), (1, 1), (1, 5001), (161, 5000), (-1, 200)]:
        with pytest.raises(ValueError):
            pro.generate(tmp_path, count, cap)
    post.assert_not_called()
    tasks = pro.tasks()
    answers = [
        dict(
            id=i,
            question="What is the computed metric for this dataset?",
            expression=r[-1],
        )
        for i, r in enumerate(tasks[:8])
    ]
    answers[0]["expression"] += " or open('do-not-run')"
    answers[1]["expression"] = "0"
    answers[2]["question"] = "do not train <|im_end|>"
    answers[3]["expression"] = "sum((((("
    response = dict(
        model=pro.MODEL,
        usage=dict(prompt_tokens=50, completion_tokens=75),
        choices=[
            dict(
                finish_reason="stop",
                message={"content": json.dumps({"solutions": answers})},
            )
        ],
    )
    post.return_value = io.BytesIO(json.dumps(response).encode())
    pro.generate(tmp_path, 1, 2)
    pro.generate(tmp_path, 1, 2)
    assert post.call_count == 1
    request = json.loads(post.call_args.args[0].data)
    assert request["max_tokens"] == pro.MAX_OUTPUT
    for task in json.loads(request["messages"][1]["content"]):
        assert set(task) == {"id", "metric", "domain", "schema"}
    assert [i for i, *_ in pro.accepted(tmp_path, 1)] == [4, 5, 6, 7]
    assert "fake" not in (tmp_path / "000.request").read_text()
    assert (
        hashlib.sha256(post.call_args.args[0].data).hexdigest()
        == json.loads((tmp_path / "000.json").read_text())["request_sha256"]
    )
