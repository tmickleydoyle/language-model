"""Tests for the tokenizer wrapper."""

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from language_model.tokenizer_hf import HFTokenizer

TEXTS = ["the cat sat on the mat", "the dog sat on the log", "a cat and a dog"] * 20


@pytest.fixture
def tokenizer_dir(tmp_path):
    """A small BPE tokenizer, built the way train_autocomplete_tokenizer.py does."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(TEXTS, trainer)
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    return tmp_path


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


def test_missing_tokenizer_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        HFTokenizer(tmp_path / "nowhere")
