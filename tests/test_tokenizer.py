"""Tests for the tokenizer wrapper."""

import json

import pytest

from language_model.tokenizer_hf import CODE_SPECIAL_TOKENS, HFTokenizer


def test_loads_from_a_directory_or_a_file(tokenizer_dir):
    from_dir = HFTokenizer(tokenizer_dir)
    from_file = HFTokenizer(str(tokenizer_dir / "tokenizer.json"))

    assert from_dir.vocab_size == from_file.vocab_size > 4
    assert from_dir.encode("the cat") == from_file.encode("the cat")


def test_special_tokens_take_the_first_ids(tokenizer_dir):
    tokenizer = HFTokenizer(tokenizer_dir)

    assert (tokenizer.PAD_TOKEN_ID, tokenizer.BOS_TOKEN_ID, tokenizer.EOS_TOKEN_ID) == (
        0,
        2,
        3,
    )


def test_text_survives_a_round_trip(tokenizer_dir):
    tokenizer = HFTokenizer(tokenizer_dir)
    text = "the cat sat on the log"

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_special_tokens_are_left_out_of_decoded_text(tokenizer_dir):
    tokenizer = HFTokenizer(tokenizer_dir)
    ids = [tokenizer.BOS_TOKEN_ID, *tokenizer.encode("a dog"), tokenizer.EOS_TOKEN_ID]

    assert tokenizer.decode(ids, skip_special_tokens=True) == "a dog"


def test_characters_the_corpus_never_used_still_round_trip(tokenizer_dir):
    tokenizer = HFTokenizer(tokenizer_dir)
    text = "Zürich costs 5€ ✓"

    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_fingerprint_identifies_the_tokenizer_file(tokenizer_dir, tmp_path):
    tokenizer = HFTokenizer(tokenizer_dir)
    same = HFTokenizer(tokenizer_dir / "tokenizer.json")

    other_dir = tmp_path / "other"
    other_dir.mkdir()
    content = (tokenizer_dir / "tokenizer.json").read_text()
    (other_dir / "tokenizer.json").write_text(
        content.replace("<pad>", "<pad>", 1) + "\n"
    )
    other = HFTokenizer(other_dir)

    assert tokenizer.fingerprint == same.fingerprint
    assert tokenizer.fingerprint != other.fingerprint

    tokenizer.check_fingerprint(tokenizer.fingerprint, "a model")
    tokenizer.check_fingerprint(None, "a model saved before fingerprints")
    with pytest.raises(ValueError, match="different tokenizer"):
        tokenizer.check_fingerprint(other.fingerprint, "a model")


def test_code_tokens_follow_the_four_every_tokenizer_has(tokenizer_dir, code_tokenizer):
    plain = HFTokenizer(tokenizer_dir)

    assert not plain.has_code_tokens
    assert code_tokenizer.has_code_tokens
    assert code_tokenizer.EOS_TOKEN_ID == 3
    assert [code_tokenizer.special_id(token) for token in CODE_SPECIAL_TOKENS] == list(
        range(4, 4 + len(CODE_SPECIAL_TOKENS))
    )
    with pytest.raises(ValueError, match="--code-tokens"):
        plain.special_id("<|fim_prefix|>")


def test_special_token_names_in_source_text_stay_text(code_tokenizer):
    """A file may contain the string '<eos>'; it must not end the sequence."""
    source = "if (token === '<eos>' || token === '<|fim_middle|>') return"
    special = set(range(4 + len(CODE_SPECIAL_TOKENS)))

    parsed = code_tokenizer.encode(source)
    literal = code_tokenizer.encode_literal(source)

    assert code_tokenizer.EOS_TOKEN_ID in parsed
    assert not special & set(literal)
    assert code_tokenizer.decode(literal) == source


def test_missing_tokenizer_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        HFTokenizer(tmp_path / "nowhere")


def test_a_tokenizer_that_came_with_a_model_names_its_own_special_tokens(
    code_tokenizer_dir,
):
    """In the file transformers reads them from: no <bos>, another token ends a text."""
    settings = {
        "bos_token": None,
        "unk_token": None,
        "eos_token": {"content": "<|im_end|>"},
        "pad_token": "<|fim_pad|>",
    }
    (code_tokenizer_dir / "tokenizer_config.json").write_text(json.dumps(settings))

    tokenizer = HFTokenizer(code_tokenizer_dir)

    assert tokenizer.EOS_TOKEN_ID == tokenizer.special_id("<|im_end|>")
    assert tokenizer.PAD_TOKEN_ID == tokenizer.special_id("<|fim_pad|>")
    assert tokenizer.BOS_TOKEN_ID is None and tokenizer.UNK_TOKEN_ID is None


def test_a_tokenizer_with_no_token_to_end_a_text_is_refused(code_tokenizer_dir):
    settings = {"eos_token": "<|not_there|>"}
    (code_tokenizer_dir / "tokenizer_config.json").write_text(json.dumps(settings))

    with pytest.raises(ValueError, match="to end a text"):
        HFTokenizer(code_tokenizer_dir)


def test_a_token_name_in_source_is_text_however_the_tokenizer_marks_it(
    code_tokenizer_dir,
):
    """Published tokenizers do not mark their fill-in-the-middle tokens as special."""
    file = code_tokenizer_dir / "tokenizer.json"
    spec = json.loads(file.read_text())
    for added in spec["added_tokens"]:
        added["special"] = added["content"] in ("<pad>", "<unk>", "<bos>", "<eos>")
    file.write_text(json.dumps(spec))
    tokenizer = HFTokenizer(code_tokenizer_dir)
    source = "const marker = '<|fim_middle|>' // or <eos>"

    ids = tokenizer.encode_literal(source)

    assert tokenizer.special_id("<|fim_middle|>") not in ids
    assert tokenizer.EOS_TOKEN_ID not in ids
    assert tokenizer.decode(ids) == source
    assert tokenizer.special_id("<|fim_middle|>") in tokenizer.encode(source)
