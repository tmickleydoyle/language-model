"""Training samples for a code model: files, fill-in-the-middle and edits.

A base model can only do what its training data showed it, so the three things
a coding assistant is asked for are each a kind of sample:

- **Files.** The files of a repository one after another, each under a header
  with its path. Plain next-token prediction: this is what teaches the model to
  write code, a file at a time.
- **Fill-in-the-middle.** A file cut at a cursor. The model reads what is before
  and after the cursor and writes what belongs in between, which is what an
  editor asks for on every keystroke.
- **Edits.** A file and a change to make, both taken from a commit. The model
  reads the whole file and answers with search/replace blocks, or says that
  nothing needs to change.

The prompts are built here for training and for inference alike, and token for
token the way llama.cpp builds them, so a model exported with
scripts/export_llama.py is used the way it was trained.
"""

import difflib
import random
import re
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from ..tokenizer_hf import HFTokenizer

# One search text and what replaces it
EditBlock = Tuple[str, str]

# Longest piece the model is asked to fill in, and the most lines after the
# cursor line that a block completion takes.
MAX_MIDDLE_CHARS = 1200
MAX_BLOCK_LINES = 12
# A line that only closes what the line at the cursor opened belongs to the block.
BLOCK_CLOSERS = ("}", ")", "]", "</")
# A file is cut once in every stretch of this many characters per token of a
# sample, so that all of a long file is used. Three is fewer than a token
# holds on average: neighbouring samples overlap a little rather than leave gaps.
CHARS_PER_TOKEN = 3
# No token is longer than this, so text further from the cursor than this many
# characters per token of room cannot be part of a prompt and is not encoded.
MAX_CHARS_PER_TOKEN = 16

# How a file is cut: any span of characters, the rest of one line, or (what is
# left) the rest of a line and the lines nested under it.
SPAN_RATE = 0.2
LINE_RATE = 0.4

SEARCH_MARK = "<<<<<<< SEARCH"
DIVIDER = "======="
REPLACE_MARK = ">>>>>>> REPLACE"
EDIT_BLOCK = re.compile(
    rf"^{SEARCH_MARK}\n(.*?)^{DIVIDER}\n(.*?)^{REPLACE_MARK}$", re.DOTALL | re.MULTILINE
)
# Lines of unchanged text kept around a change, tried in turn until every
# search text occurs exactly once in the file.
CONTEXT_LINES = (1, 3, 6)

# Share of fill-in-the-middle samples that start with the repository and path.
# llama.cpp writes that header only when the context has room to spare, which
# with its default settings it has not, so the model has to know both forms.
HEADER_RATE = 0.5

NO_CHANGES = "No changes needed."
FOLLOW_UP_REQUEST = "I made the change below. Update the rest of the file to match."
# Share of edit samples in which the change is already made, and in which the
# first change is given and the rest of the file has to follow.
NO_CHANGE_RATE = 0.1
FOLLOW_UP_RATE = 0.3


@dataclass
class CodeSample:
    """One training sample: its kind ("files", "infill" or "edit") and tokens."""

    kind: str
    tokens: List[int]


def file_header(
    tokenizer: HFTokenizer, path: Optional[str], repo: Optional[str] = None
) -> List[int]:
    """The repository and path lines that come before a file's content."""
    ids: List[int] = []
    if repo:
        ids.append(tokenizer.special_id("<|repo_name|>"))
        ids.extend(tokenizer.encode_literal(repo + "\n"))
    if path:
        ids.append(tokenizer.special_id("<|file_sep|>"))
        ids.extend(tokenizer.encode_literal(path + "\n"))
    return ids


def files_sample(
    tokenizer: HFTokenizer,
    files: Sequence[Tuple[Optional[str], str]],
    repo: Optional[str] = None,
) -> List[int]:
    """The (path, content) files of one repository as a single sequence."""
    ids = file_header(tokenizer, None, repo)
    for path, content in files:
        ids.extend(file_header(tokenizer, path))
        ids.extend(tokenizer.encode_literal(content))
    ids.append(tokenizer.EOS_TOKEN_ID)
    return ids


def split_at_cursor(
    text: str, rng: random.Random, first: int = 0, last: Optional[int] = None
) -> Tuple[str, str, str]:
    """Cut ``text`` into (prefix, middle, suffix) where an editor might ask.

    The middle is the rest of the cursor's line, that and the lines nested
    under it, or now and then any span of characters. The cursor is put on a
    line that starts in ``text[first:last]``. The three parts always join back
    into ``text``; the middle is empty if there is nothing to cut.
    """
    last = len(text) if last is None else min(last, len(text))
    lines = text.splitlines(keepends=True)
    line_starts = [0]
    for line in lines:
        line_starts.append(line_starts[-1] + len(line))
    candidates = [
        index
        for index, line in enumerate(lines)
        if line.strip() and first <= line_starts[index] < last
    ]
    if not candidates:
        return text, "", ""

    roll = rng.random()
    if roll < SPAN_RATE:
        start = rng.randrange(first, last)
        end = min(len(text), start + rng.randint(1, MAX_MIDDLE_CHARS))
        return text[:start], text[start:end], text[end:]

    index = rng.choice(candidates)
    body = lines[index].rstrip("\r\n")
    indent = len(body) - len(body.lstrip())
    line_start = line_starts[index]
    start = line_start + rng.randint(indent, len(body) - 1)
    end = line_start + len(body)

    if roll >= SPAN_RATE + LINE_RATE:
        final = index
        limit = min(len(lines), index + 1 + rng.randint(1, MAX_BLOCK_LINES))
        while final + 1 < limit and _is_nested(lines[final + 1], indent):
            final += 1
        if (
            final > index
            and final + 1 < len(lines)
            and _closes(lines[final + 1], indent)
        ):
            final += 1
        while final > index and not lines[final].strip():
            final -= 1
        block_end = line_starts[final] + len(lines[final].rstrip("\r\n"))
        if block_end - start <= MAX_MIDDLE_CHARS:
            end = block_end

    return text[:start], text[start:end], text[end:]


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip())


def _is_nested(line: str, indent: int) -> bool:
    """Whether a line belongs to the block opened by a line indented ``indent``."""
    return not line.strip() or _indent(line) > indent


def _closes(line: str, indent: int) -> bool:
    return _indent(line) == indent and line.lstrip().startswith(BLOCK_CLOSERS)


def infill_prompt(
    tokenizer: HFTokenizer,
    prefix: str,
    suffix: str,
    path: Optional[str] = None,
    repo: Optional[str] = None,
    max_tokens: Optional[int] = None,
) -> List[int]:
    """The tokens after which the model writes what goes between prefix and suffix.

    With ``max_tokens`` the text nearest the cursor is kept: the suffix gets at
    most a quarter of the room and the prefix the rest, cut at its start.
    """
    head = file_header(tokenizer, path, repo)
    if max_tokens is not None:
        reach = max_tokens * MAX_CHARS_PER_TOKEN
        prefix, suffix = prefix[max(0, len(prefix) - reach) :], suffix[:reach]
    prefix_ids = tokenizer.encode_literal(prefix)
    suffix_ids = tokenizer.encode_literal(suffix)
    if max_tokens is not None:
        room = max(0, max_tokens - len(head) - 3)
        suffix_ids = suffix_ids[: room // 4]
        keep = room - len(suffix_ids)
        prefix_ids = prefix_ids[max(0, len(prefix_ids) - keep) :]
    return [
        *head,
        tokenizer.special_id("<|fim_prefix|>"),
        *prefix_ids,
        tokenizer.special_id("<|fim_suffix|>"),
        *suffix_ids,
        tokenizer.special_id("<|fim_middle|>"),
    ]


def infill_sample(
    tokenizer: HFTokenizer,
    text: str,
    rng: random.Random,
    max_tokens: int,
    path: Optional[str] = None,
    repo: Optional[str] = None,
    first: int = 0,
    last: Optional[int] = None,
) -> Optional[List[int]]:
    """A fill-in-the-middle sample cut from ``text``, or None if no cut fits.

    The cursor is put on a line that starts in ``text[first:last]``.
    """
    if rng.random() >= HEADER_RATE:
        path = repo = None
    prefix, middle, suffix = split_at_cursor(text, rng, first, last)
    middle_ids = tokenizer.encode_literal(middle)
    if not middle_ids or len(middle_ids) > max_tokens // 4:
        return None
    prompt = infill_prompt(
        tokenizer, prefix, suffix, path, repo, max_tokens - len(middle_ids) - 1
    )
    return [*prompt, *middle_ids, tokenizer.EOS_TOKEN_ID]


def infill_samples(
    tokenizer: HFTokenizer,
    text: str,
    rng: random.Random,
    max_tokens: int,
    path: Optional[str] = None,
    repo: Optional[str] = None,
) -> List[List[int]]:
    """Fill-in-the-middle samples that between them use all of ``text``.

    One sample only holds ``max_tokens`` around its cursor, so a longer file is
    cut once in every stretch that a sample has room for.
    """
    stretch = max_tokens * CHARS_PER_TOKEN
    samples = (
        infill_sample(
            tokenizer, text, rng, max_tokens, path, repo, first, first + stretch
        )
        for first in range(0, len(text), stretch)
    )
    return [sample for sample in samples if sample is not None]


def apply_edit_blocks(text: str, blocks: Sequence[EditBlock]) -> Optional[str]:
    """Apply search/replace blocks in order.

    Returns None unless every search text occurs exactly once: a block that
    matches nowhere, or in two places, does not say what to change.
    """
    for search, replace in blocks:
        if not search or text.count(search) != 1:
            return None
        text = text.replace(search, replace, 1)
    return text


def format_edit_blocks(path: str, blocks: Sequence[EditBlock]) -> str:
    """Write blocks the way coding assistants exchange them."""
    return "\n".join(
        f"{path}\n{SEARCH_MARK}\n{search}{DIVIDER}\n{replace}{REPLACE_MARK}"
        for search, replace in blocks
    )


def parse_edit_blocks(text: str) -> List[EditBlock]:
    """The blocks in ``text``, as written by ``format_edit_blocks``."""
    return [(match.group(1), match.group(2)) for match in EDIT_BLOCK.finditer(text)]


def edit_blocks(old: str, new: str) -> Optional[List[EditBlock]]:
    """The search/replace blocks that turn ``old`` into ``new``.

    Returns None when the two are equal or no set of blocks survives being
    written, read back and applied, for example because a changed line has
    no line break or the file contains the block markers itself.
    """
    old_lines = old.splitlines(keepends=True)
    new_lines = new.splitlines(keepends=True)
    matcher = difflib.SequenceMatcher(a=old_lines, b=new_lines, autojunk=False)
    for context in CONTEXT_LINES:
        blocks = [
            (
                "".join(old_lines[group[0][1] : group[-1][2]]),
                "".join(new_lines[group[0][3] : group[-1][4]]),
            )
            for group in matcher.get_grouped_opcodes(context)
        ]
        written = parse_edit_blocks(format_edit_blocks("file", blocks))
        if blocks and written == blocks and apply_edit_blocks(old, blocks) == new:
            return blocks
    return None


def edit_prompt(
    tokenizer: HFTokenizer, request: str, path: str, content: str
) -> List[int]:
    """A chat turn asking for a change to one file, up to where the answer starts."""
    turn_start = tokenizer.special_id("<|im_start|>")
    return [
        turn_start,
        *tokenizer.encode_literal(f"user\n{request}\n"),
        tokenizer.special_id("<|file_sep|>"),
        *tokenizer.encode_literal(f"{path}\n{content}"),
        tokenizer.special_id("<|im_end|>"),
        *tokenizer.encode_literal("\n"),
        turn_start,
        *tokenizer.encode_literal("assistant\n"),
    ]


def edit_sample(
    tokenizer: HFTokenizer,
    old: str,
    new: str,
    request: str,
    path: str,
    rng: random.Random,
    max_tokens: int,
) -> Optional[List[int]]:
    """An edit sample from a commit, or None if it has no blocks or is too long.

    Most samples ask for the commit's change and answer with all of its
    blocks. Some give the first block as already made and ask for the rest,
    which is the model scanning a file for what else has to change. In a few
    the change is already made and the answer is that nothing needs to change.
    """
    if len(old) > max_tokens * MAX_CHARS_PER_TOKEN:
        # Too long to fit whatever its blocks are: do not spend time finding them
        return None
    blocks = edit_blocks(old, new)
    if blocks is None:
        return None

    content, answer = old, format_edit_blocks(path, blocks)
    roll = rng.random()
    if roll < NO_CHANGE_RATE:
        content, answer = new, NO_CHANGES
    elif roll < NO_CHANGE_RATE + FOLLOW_UP_RATE and len(blocks) > 1:
        started = apply_edit_blocks(old, blocks[:1])
        remaining = None if started is None else edit_blocks(started, new)
        if started is not None and remaining is not None:
            request = f"{FOLLOW_UP_REQUEST}\n{format_edit_blocks(path, blocks[:1])}"
            content, answer = started, format_edit_blocks(path, remaining)

    ids = [
        *edit_prompt(tokenizer, request, path, content),
        *tokenizer.encode_literal(answer),
        tokenizer.special_id("<|im_end|>"),
        tokenizer.EOS_TOKEN_ID,
    ]
    return ids if len(ids) <= max_tokens else None


def samples_from_records(
    tokenizer: HFTokenizer,
    records: Sequence[Mapping[str, Any]],
    rng: random.Random,
    max_tokens: int,
    infill_rate: float = 0.5,
    edit_rate: float = 1.0,
) -> List[CodeSample]:
    """Turn the records of one repository into training samples.

    A record holds a file's ``text`` and, if known, its ``path`` and ``repo``. A
    record that also has ``old`` is a commit: ``old`` is the file before it,
    ``text`` the file after it and ``message`` what it did. A record marked
    ``repeat`` is another version of a file an earlier record already held, and
    is used for its commit only.

    Each file is cut into fill-in-the-middle samples with probability
    ``infill_rate``; the others are written out together as the repository's
    files. Each commit becomes an edit sample as well, with probability
    ``edit_rate``.
    """
    samples: List[CodeSample] = []
    repo = next((record.get("repo") for record in records if record.get("repo")), None)
    whole_files: List[Tuple[Optional[str], str]] = []

    for record in records:
        text, path = record["text"], record.get("path")
        if "old" in record and rng.random() < edit_rate:
            edit = edit_sample(
                tokenizer,
                record["old"],
                text,
                record.get("message") or f"Update {path}",
                path or "file",
                rng,
                max_tokens,
            )
            if edit is not None:
                samples.append(CodeSample("edit", edit))
        if record.get("repeat"):
            continue

        infills: List[List[int]] = []
        if rng.random() < infill_rate:
            infills = infill_samples(tokenizer, text, rng, max_tokens, path, repo)
        if not infills:
            whole_files.append((path, text))
        samples.extend(CodeSample("infill", infill) for infill in infills)

    if whole_files:
        samples.append(CodeSample("files", files_sample(tokenizer, whole_files, repo)))
    return samples
