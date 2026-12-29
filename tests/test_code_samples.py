"""Tests for the samples a code model is trained on."""

import random

import pytest

from language_model.data import code_samples
from language_model.data.code_samples import (
    FOLLOW_UP_REQUEST,
    MAX_MIDDLE_CHARS,
    NO_CHANGES,
    apply_edit_blocks,
    edit_blocks,
    edit_prompt,
    edit_sample,
    files_sample,
    format_edit_blocks,
    infill_prompt,
    infill_sample,
    infill_samples,
    parse_edit_blocks,
    samples_from_records,
    split_at_cursor,
)

SOURCE = """import { api } from './api'

export function load(id: string) {
  const url = '/items/' + id
  if (!id) {
    throw new Error('missing id')
  }
  return api.get(url)
}

export const limit = 20
"""


class Scripted(random.Random):
    """A generator that returns the given values instead of random ones."""

    def __init__(self, roll, choice=None, ints=()):
        super().__init__(0)
        self._roll, self._choice, self._ints = roll, choice, list(ints)

    def random(self):
        return self._roll

    def choice(self, sequence):
        return sequence[self._choice]

    def randint(self, low, high):
        return self._ints.pop(0) if self._ints else low


def special(tokenizer, name):
    return tokenizer.special_id(name)


def between(ids, start, end):
    """The tokens after the id ``start`` and before the id ``end``."""
    return ids[ids.index(start) + 1 : ids.index(end)]


class TestSplitAtCursor:
    @pytest.mark.parametrize("seed", range(60))
    def test_the_parts_join_back_into_the_text(self, seed):
        prefix, middle, suffix = split_at_cursor(SOURCE, random.Random(seed))

        assert prefix + middle + suffix == SOURCE
        assert 0 < len(middle) <= MAX_MIDDLE_CHARS

    def test_text_with_nothing_in_it_is_not_cut(self):
        assert split_at_cursor("\n\n  \n", random.Random(0)) == ("\n\n  \n", "", "")

    def test_rest_of_the_line(self):
        # The line "  return api.get(url)", cursor after "  return "
        rng = Scripted(roll=0.3, choice=6, ints=[9])

        prefix, middle, suffix = split_at_cursor(SOURCE, rng)

        assert prefix.endswith("  return ")
        assert middle == "api.get(url)"
        assert suffix.startswith("\n}\n")

    def test_block_takes_the_nested_lines_and_what_closes_them(self):
        # The line "  if (!id) {", cursor at its first character
        rng = Scripted(roll=0.9, choice=3, ints=[2, 12])

        prefix, middle, suffix = split_at_cursor(SOURCE, rng)

        assert middle == "if (!id) {\n    throw new Error('missing id')\n  }"
        assert suffix.startswith("\n  return api.get(url)")

    def test_block_without_nested_lines_is_the_rest_of_the_line(self):
        rng = Scripted(roll=0.9, choice=0, ints=[0, 12])

        _, middle, _ = split_at_cursor(SOURCE, rng)

        assert middle == "import { api } from './api'"

    @pytest.mark.parametrize("seed", range(30))
    def test_cursor_stays_in_the_stretch_it_is_given(self, seed):
        first, last = 60, 140

        prefix, middle, _ = split_at_cursor(SOURCE, random.Random(seed), first, last)

        line_start = prefix.rfind("\n") + 1
        assert middle and (first <= line_start < last or first <= len(prefix) < last)

    def test_any_span(self):
        rng = Scripted(roll=0.1, ints=[40])
        rng.randrange = lambda start, stop: 7

        prefix, middle, suffix = split_at_cursor(SOURCE, rng)

        assert (prefix, middle) == (SOURCE[:7], SOURCE[7:47])


class TestInfill:
    def test_prompt_is_header_prefix_suffix_in_that_order(self, code_tokenizer):
        tok = code_tokenizer
        ids = infill_prompt(tok, "const a = ", "\nconst b = 2\n", "src/a.ts", "me/app")

        fim_prefix = special(tok, "<|fim_prefix|>")
        fim_suffix = special(tok, "<|fim_suffix|>")
        fim_middle = special(tok, "<|fim_middle|>")
        assert ids[0] == special(tok, "<|repo_name|>")
        assert (
            tok.decode(between(ids, ids[0], special(tok, "<|file_sep|>"))) == "me/app\n"
        )
        assert (
            tok.decode(between(ids, special(tok, "<|file_sep|>"), fim_prefix))
            == "src/a.ts\n"
        )
        assert tok.decode(between(ids, fim_prefix, fim_suffix)) == "const a = "
        assert tok.decode(between(ids, fim_suffix, fim_middle)) == "\nconst b = 2\n"
        assert ids[-1] == fim_middle

    def test_prompt_without_a_path_has_no_header(self, code_tokenizer):
        ids = infill_prompt(code_tokenizer, "a", "b")

        assert ids[0] == special(code_tokenizer, "<|fim_prefix|>")

    def test_a_short_budget_keeps_the_text_nearest_the_cursor(self, code_tokenizer):
        tok = code_tokenizer
        prefix, suffix = SOURCE[:150], SOURCE[150:]

        ids = infill_prompt(tok, prefix, suffix, max_tokens=40)

        kept_prefix = tok.decode(
            between(ids, special(tok, "<|fim_prefix|>"), special(tok, "<|fim_suffix|>"))
        )
        kept_suffix = tok.decode(
            between(ids, special(tok, "<|fim_suffix|>"), special(tok, "<|fim_middle|>"))
        )
        assert len(ids) == 40
        assert prefix.endswith(kept_prefix) and suffix.startswith(kept_suffix)
        assert 0 < len(kept_suffix) < len(kept_prefix)

    def test_some_samples_have_no_header(self, code_tokenizer):
        """llama.cpp leaves the header out when the context is short."""
        tok = code_tokenizer
        firsts = {
            infill_sample(tok, SOURCE, random.Random(seed), 4096, "a.ts", "me/app")[0]
            for seed in range(40)
        }

        assert firsts == {special(tok, "<|repo_name|>"), special(tok, "<|fim_prefix|>")}

    @pytest.mark.parametrize("seed", range(20))
    def test_sample_is_the_prompt_then_the_missing_piece(self, code_tokenizer, seed):
        tok = code_tokenizer
        ids = infill_sample(tok, SOURCE, random.Random(seed), 4096, "a.ts")

        fim_middle = special(tok, "<|fim_middle|>")
        prefix = between(
            ids, special(tok, "<|fim_prefix|>"), special(tok, "<|fim_suffix|>")
        )
        suffix = between(ids, special(tok, "<|fim_suffix|>"), fim_middle)
        middle = ids[ids.index(fim_middle) + 1 : -1]
        assert ids[-1] == tok.EOS_TOKEN_ID
        assert tok.decode(prefix) + tok.decode(middle) + tok.decode(suffix) == SOURCE

    def test_sample_respects_the_token_budget(self, code_tokenizer):
        for seed in range(20):
            ids = infill_sample(code_tokenizer, SOURCE, random.Random(seed), 64)
            assert ids is None or len(ids) <= 64

    def test_nothing_to_fill_in_gives_no_sample(self, code_tokenizer):
        assert infill_sample(code_tokenizer, "\n\n", random.Random(0), 64) is None

    def test_a_long_file_is_cut_once_in_every_stretch(
        self, code_tokenizer, monkeypatch
    ):
        tok = code_tokenizer
        monkeypatch.setattr(code_samples, "SPAN_RATE", 0.0)
        text = "".join(f"const value{line} = {line}\n" for line in range(400))
        stretch = 256 * code_samples.CHARS_PER_TOKEN

        samples = infill_samples(tok, text, random.Random(0), 256)

        assert len(samples) == -(-len(text) // stretch)
        cursors = []
        for ids in samples:
            assert len(ids) <= 256
            prefix = between(
                ids, special(tok, "<|fim_prefix|>"), special(tok, "<|fim_suffix|>")
            )
            middle = ids[ids.index(special(tok, "<|fim_middle|>")) + 1 : -1]
            cursors.append(text.index(tok.decode(prefix) + tok.decode(middle)))
        # Each cut lies further into the file than the one before it
        assert cursors == sorted(cursors) and len(set(cursors)) == len(cursors)

    def test_text_far_from_the_cursor_is_not_encoded(self, code_tokenizer, monkeypatch):
        encoded = []
        original = code_tokenizer.encode_literal
        monkeypatch.setattr(
            code_tokenizer,
            "encode_literal",
            lambda text: encoded.append(len(text)) or original(text),
        )

        infill_prompt(code_tokenizer, "a" * 100_000, "b" * 100_000, max_tokens=32)

        assert max(encoded) == 32 * code_samples.MAX_CHARS_PER_TOKEN


class TestEditBlocks:
    NEW = SOURCE.replace("id: string", "id: number").replace("limit = 20", "limit = 50")

    def test_blocks_turn_the_old_text_into_the_new(self):
        blocks = edit_blocks(SOURCE, self.NEW)

        assert len(blocks) == 2
        assert apply_edit_blocks(SOURCE, blocks) == self.NEW
        assert all(SOURCE.count(search) == 1 for search, _ in blocks)

    def test_blocks_survive_being_written_and_read_back(self):
        blocks = edit_blocks(SOURCE, self.NEW)

        written = format_edit_blocks("src/load.ts", blocks)

        assert written.startswith("src/load.ts\n<<<<<<< SEARCH\n")
        assert parse_edit_blocks(written) == blocks

    def test_a_repeated_line_gets_enough_context_to_be_found(self):
        old = "".join(f"// part {part}\nvalue = 1\n\n" for part in range(4))
        new = old.replace("// part 2\nvalue = 1", "// part 2\nvalue = 2")

        blocks = edit_blocks(old, new)

        assert blocks == [("// part 2\nvalue = 1\n\n", "// part 2\nvalue = 2\n\n")]

    def test_no_blocks_for_equal_texts_or_markers_in_the_file(self):
        conflicted = "a\n=======\nb\n"

        assert edit_blocks(SOURCE, SOURCE) is None
        assert edit_blocks(conflicted, conflicted.replace("b", "c")) is None

    def test_a_block_that_matches_nowhere_or_twice_is_not_applied(self):
        assert apply_edit_blocks("a\nb\n", [("c\n", "d\n")]) is None
        assert apply_edit_blocks("a\na\n", [("a\n", "b\n")]) is None
        assert apply_edit_blocks("a\n", [("", "b\n")]) is None


class TestEditSample:
    NEW = TestEditBlocks.NEW

    def answer(self, tok, ids):
        start = len(ids) - 1 - ids[::-1].index(special(tok, "<|im_start|>"))
        return tok.decode(ids[start + 1 : -2]).removeprefix("assistant\n")

    def shown_file(self, tok, ids):
        content = tok.decode(
            between(ids, special(tok, "<|file_sep|>"), special(tok, "<|im_end|>"))
        )
        return content.removeprefix("src/load.ts\n")

    def sample(self, tok, roll):
        return edit_sample(
            tok,
            SOURCE,
            self.NEW,
            "Use numeric ids",
            "src/load.ts",
            Scripted(roll),
            4096,
        )

    def test_asked_for_change_is_answered_with_its_blocks(self, code_tokenizer):
        tok = code_tokenizer
        ids = self.sample(tok, roll=0.9)

        assert ids[0] == special(tok, "<|im_start|>")
        assert ids[-2:] == [special(tok, "<|im_end|>"), tok.EOS_TOKEN_ID]
        assert tok.decode(ids[1 : ids.index(special(tok, "<|file_sep|>"))]) == (
            "user\nUse numeric ids\n"
        )
        assert self.shown_file(tok, ids) == SOURCE
        blocks = parse_edit_blocks(self.answer(tok, ids))
        assert apply_edit_blocks(SOURCE, blocks) == self.NEW

    def test_follow_up_gives_the_first_change_and_asks_for_the_rest(
        self, code_tokenizer
    ):
        tok = code_tokenizer
        ids = self.sample(tok, roll=0.2)

        request = tok.decode(ids[1 : ids.index(special(tok, "<|file_sep|>"))])
        started = self.shown_file(tok, ids)
        assert FOLLOW_UP_REQUEST in request
        assert "id: number" in started and "limit = 20" in started
        assert apply_edit_blocks(SOURCE, parse_edit_blocks(request)) == started
        remaining = parse_edit_blocks(self.answer(tok, ids))
        assert len(remaining) == 1
        assert apply_edit_blocks(started, remaining) == self.NEW

    def test_a_change_that_is_already_made_needs_no_changes(self, code_tokenizer):
        tok = code_tokenizer
        ids = self.sample(tok, roll=0.05)

        assert self.shown_file(tok, ids) == self.NEW
        assert self.answer(tok, ids) == NO_CHANGES

    def test_no_sample_without_a_change_or_past_the_budget(self, code_tokenizer):
        tok = code_tokenizer

        assert (
            edit_sample(tok, SOURCE, SOURCE, "x", "a.ts", Scripted(0.9), 4096) is None
        )
        assert (
            edit_sample(tok, SOURCE, self.NEW, "x", "a.ts", Scripted(0.9), 64) is None
        )

    def test_a_file_too_long_to_fit_is_not_compared(self, code_tokenizer, monkeypatch):
        def fail(old, new):
            raise AssertionError("compared a file that cannot fit")

        monkeypatch.setattr(code_samples, "edit_blocks", fail)
        long = SOURCE * 40

        sample = edit_sample(
            code_tokenizer, long, long + "// end\n", "x", "a.ts", Scripted(0.9), 64
        )

        assert sample is None

    def test_prompt_ends_where_the_answer_starts(self, code_tokenizer):
        tok = code_tokenizer
        prompt = edit_prompt(tok, "Use numeric ids", "src/load.ts", SOURCE)

        assert self.sample(tok, roll=0.9)[: len(prompt)] == prompt
        assert prompt.count(special(tok, "<|im_start|>")) == 2
        assert tok.decode(prompt).endswith("\nassistant\n")


class TestSamplesFromRecords:
    def test_files_of_a_repository_are_written_under_their_paths(self, code_tokenizer):
        tok = code_tokenizer
        ids = files_sample(
            tok, [("a.ts", "let a = 1\n"), ("b.ts", "let b = 2\n")], "me/app"
        )

        file_sep = special(tok, "<|file_sep|>")
        assert ids[0] == special(tok, "<|repo_name|>")
        assert ids.count(file_sep) == 2
        assert ids[-1] == tok.EOS_TOKEN_ID
        assert tok.decode(ids) == "me/app\na.ts\nlet a = 1\nb.ts\nlet b = 2\n"

    def test_each_record_becomes_a_sample_of_its_kind(self, code_tokenizer):
        records = [
            {"repo": "me/app", "path": "a.ts", "text": SOURCE},
            {"repo": "me/app", "path": "b.ts", "text": SOURCE},
            {
                "repo": "me/app",
                "path": "c.ts",
                "text": TestEditBlocks.NEW,
                "old": SOURCE,
                "message": "Use numeric ids",
            },
        ]

        whole = samples_from_records(
            code_tokenizer, records, random.Random(0), 4096, infill_rate=0.0
        )
        cut = samples_from_records(
            code_tokenizer, records, random.Random(0), 4096, infill_rate=1.0
        )

        assert [sample.kind for sample in whole] == ["edit", "files"]
        assert [sample.kind for sample in cut] == ["infill", "infill", "edit", "infill"]
        # The file after the commit is one of the repository's files too
        assert whole[1].tokens.count(special(code_tokenizer, "<|file_sep|>")) == 3

    def test_edit_rate_decides_how_many_commits_become_edits(self, code_tokenizer):
        commit = {"path": "c.ts", "text": TestEditBlocks.NEW, "old": SOURCE}

        def kinds(edit_rate):
            samples = samples_from_records(
                code_tokenizer, [commit], random.Random(0), 4096, 0.0, edit_rate
            )
            return [sample.kind for sample in samples]

        assert kinds(1.0) == ["edit", "files"]
        assert kinds(0.0) == ["files"]

    def test_another_version_of_a_file_is_used_for_its_commit_only(
        self, code_tokenizer
    ):
        commit = {"path": "c.ts", "text": TestEditBlocks.NEW, "old": SOURCE}
        records = [commit, {**commit, "repeat": True}, {"text": SOURCE, "repeat": True}]

        samples = samples_from_records(
            code_tokenizer, records, random.Random(0), 4096, 0.0
        )

        assert [sample.kind for sample in samples] == ["edit", "edit", "files"]
        assert samples[2].tokens.count(special(code_tokenizer, "<|file_sep|>")) == 1

    def test_a_file_that_cannot_be_cut_is_kept_whole(self, code_tokenizer, monkeypatch):
        monkeypatch.setattr(code_samples, "infill_samples", lambda *args: [])
        records = [{"text": SOURCE}]

        samples = samples_from_records(
            code_tokenizer, records, random.Random(0), 64, 1.0
        )

        assert [sample.kind for sample in samples] == ["files"]
        assert samples[0].tokens[-1] == code_tokenizer.EOS_TOKEN_ID

    def test_special_token_names_in_a_file_stay_text(self, code_tokenizer):
        tok = code_tokenizer
        text = "const stop = '<eos>' // or <|fim_middle|>\n"

        ids = files_sample(tok, [(None, text)])

        assert ids.count(tok.EOS_TOKEN_ID) == 1
        assert special(tok, "<|fim_middle|>") not in ids
        assert tok.decode(ids) == text
