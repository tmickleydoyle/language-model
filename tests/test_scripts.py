"""Static checks on the scripts, which are too expensive to run in the tests.

Every script is parsed and its use of this repository is checked: the names it
imports exist, the Config fields it sets exist, and the script paths mentioned
in the docs point at real files.
"""

import ast
import importlib
import re
from pathlib import Path

import pytest

from language_model.config import Config
from language_model.training import TrainConfig

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = sorted((ROOT / "scripts").rglob("*.py"))
DOCS = [
    *(ROOT / name for name in ("README.md", "CONTRIBUTING.md", "SECURITY.md")),
    ROOT / "docs" / "code-model.md",
]
DOCUMENTS = sorted([*SCRIPTS, *DOCS])


def script_id(path: Path) -> str:
    return str(path.relative_to(ROOT))


def top_level_names(path: Path) -> set:
    """Names a module defines or imports at its top level."""
    names = set()
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                names.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
    return names


def module_file(script: Path, module: str):
    """The file a script-to-script import refers to, or None for other imports."""
    if module.startswith("scripts."):
        return ROOT / (module.replace(".", "/") + ".py")
    sibling = script.parent / f"{module}.py"
    return sibling if "." not in module and sibling.exists() else None


def test_scripts_are_found():
    assert len(SCRIPTS) >= 10


@pytest.mark.parametrize("script", SCRIPTS, ids=script_id)
def test_imports_from_this_repository_resolve(script):
    for node in ast.walk(ast.parse(script.read_text())):
        if not isinstance(node, ast.ImportFrom) or node.module is None:
            continue
        imported = [alias.name for alias in node.names]

        if node.module.split(".")[0] == "language_model":
            module = importlib.import_module(node.module)
            missing = [name for name in imported if not hasattr(module, name)]
            assert not missing, f"{node.module} has no {missing}"
            continue

        target = module_file(script, node.module)
        if target is not None:
            assert target.exists(), f"{node.module} does not exist"
            missing = sorted(set(imported) - top_level_names(target))
            assert not missing, f"{node.module} has no {missing}"


@pytest.mark.parametrize("script", SCRIPTS, ids=script_id)
def test_config_is_used_with_declared_fields(script):
    declared = set(Config.__dataclass_fields__)
    known = declared | set(dir(Config))

    for node in ast.walk(ast.parse(script.read_text())):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "Config":
            unknown = {kw.arg for kw in node.keywords if kw.arg} - declared
            assert not unknown, f"Config() has no field {sorted(unknown)}"
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in ("config", "model_config")
        ):
            assert node.attr in known, f"Config has no attribute '{node.attr}'"


@pytest.mark.parametrize("document", DOCUMENTS, ids=script_id)
def test_mentioned_scripts_exist(document):
    mentioned = set(re.findall(r"scripts/[\w/]+\.(?:py|sh)", document.read_text()))
    missing = sorted(path for path in mentioned if not (ROOT / path).exists())
    assert not missing


def documented_commands() -> list:
    """Every ``python scripts/NAME.py ...`` command in the docs, with its flags."""
    commands = []
    for document in DOCS:
        text = document.read_text().replace("\\\n", " ")
        for line in text.splitlines():
            match = re.search(r"python3? (scripts/\w+\.py)(.*)", line)
            if match:
                flags = re.findall(r"(?<!\S)(--[\w-]+)", match.group(2))
                commands.append((document.name, match.group(1), tuple(flags)))
    return commands


def test_docs_show_commands():
    assert len(documented_commands()) >= 15


@pytest.mark.parametrize("document,script,flags", sorted(set(documented_commands())))
def test_documented_flags_exist(document, script, flags):
    unknown = sorted(set(flags) - script_flags(ROOT / script))
    assert not unknown, f"{document}: {script} has no {unknown}"


def script_flags(script: Path) -> set:
    """The flags a script defines."""
    source = script.read_text()
    defined = {"--help", *re.findall(r"\"(--[\w-]+)\"", source)}
    # A flag that can be switched on and off also has a --no- form
    switches = re.findall(
        r"\"--([\w-]+)\",\s*action=argparse\.BooleanOptionalAction", source
    )
    defined.update(f"--no-{name}" for name in switches)
    if "dataclasses.fields(TrainConfig)" in source:
        # train_autocomplete.py turns every TrainConfig field into a flag
        for name, field in TrainConfig.__dataclass_fields__.items():
            flag = name.replace("_", "-")
            defined.add(f"--{flag}")
            if field.type is bool:
                defined.add(f"--no-{flag}")
    return defined


# Flags of other programs that the docs mention
FOREIGN_FLAGS = {
    "--nproc_per_node",
    "--check",
    "--outfile",
    "--outtype",
    "--cache-ram",
    "--no-mmap",
    "--no-repack",
}


@pytest.mark.parametrize("document", DOCS, ids=script_id)
def test_every_flag_written_in_the_docs_exists(document):
    known = set().union(*(script_flags(script) for script in SCRIPTS)) | FOREIGN_FLAGS
    written = set(re.findall(r"(?<![\w-])(--[a-z][\w-]*)", document.read_text()))
    assert not sorted(written - known)


def test_checkpoints_are_never_unpickled_as_code():
    """Every torch.load must be restricted to tensors and plain values."""
    sources = [*SCRIPTS, *(ROOT / "language_model").rglob("*.py")]
    loads = 0
    for source in sources:
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.Call) and ast.unparse(node.func) == "torch.load":
                loads += 1
                safe = [kw for kw in node.keywords if kw.arg == "weights_only"]
                assert safe and ast.unparse(safe[0].value) == "True", (
                    f"{script_id(source)}:{node.lineno} loads a checkpoint without "
                    "weights_only=True"
                )
    assert loads >= 6
