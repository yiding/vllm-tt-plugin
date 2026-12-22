# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""Characters split across Tekken tokens survive ``skip_special_tokens=False``.

Runs vLLM's own incremental detokenizer one token at a time over tokenizers
shipped with mistral_common (Tekken v3 and SentencePiece v7).
"""

import os
import shutil

import pytest
import vllm.config  # noqa: F401  # finish vLLM init before the plugin package,

# whose bare import re-enters vllm.platforms mid-initialization
import vllm_tt_plugin.platform as tt_platform

SPLIT_TEXT = "◇ 鬱 🧗"  # a 3-byte, a 3-byte CJK and a 4-byte character


def _data_file(name: str) -> str:
    import mistral_common

    return os.path.join(os.path.dirname(mistral_common.__file__), "data", name)


@pytest.fixture(scope="module")
def tekken_dir(tmp_path_factory) -> str:
    d = tmp_path_factory.mktemp("tekken")
    shutil.copy(_data_file("tekken_240911.json"), d / "tekken.json")
    return str(d)


@pytest.fixture(scope="module")
def spm_dir(tmp_path_factory) -> str:
    d = tmp_path_factory.mktemp("spm")
    shutil.copy(
        _data_file("mistral_instruct_tokenizer_241114.model.v7"),
        d / "tokenizer.model.v7",
    )
    return str(d)


def _load(path: str):
    from vllm.tokenizers.mistral import MistralTokenizer

    return MistralTokenizer.from_pretrained(path)


def _stream(tok, ids: list[int], n_prompt: int, skip: bool) -> str:
    """Text the engine's slow incremental detokenizer emits, one id per step."""
    from vllm.tokenizers.detokenizer_utils import detokenize_incrementally

    prev, prefix_offset, read_offset, out = None, 0, 0, ""
    for k in range(n_prompt + 1, len(ids) + 1):
        new, text, prefix_offset, read_offset = detokenize_incrementally(
            tok,
            ids[:k],
            prev,
            prefix_offset,
            read_offset,
            skip_special_tokens=skip,
        )
        prev = new if prev is None else prev + new
        out += text
    return out


def _special(tok, piece: str) -> int:
    t = tok.tokenizer
    return next(i for i in range(t.num_special_tokens) if t.id_to_piece(i) == piece)


def _case(tok) -> tuple[list[int], int]:
    """prompt ids + a reply with [TOOL_CALLS] directly before and after a split
    character, and between two of them"""
    tc = _special(tok, "[TOOL_CALLS]")
    prompt = tok.encode("prompt", add_special_tokens=False)
    pieces = [tok.encode(c, add_special_tokens=False) for c in SPLIT_TEXT.split()]
    reply = [tc, *pieces[0], tc, *pieces[1], tc, *pieces[2], tc]
    reply += tok.encode(" and " + SPLIT_TEXT, add_special_tokens=False)
    return prompt + reply, len(prompt)


def test_tekken_split_characters_survive_kept_special_tokens(tekken_dir):
    tok = _load(tekken_dir)
    ids, n = _case(tok)
    # the case really splits characters: upstream loses them
    assert any("\ufffd" in p for p in tok.convert_ids_to_tokens(ids, False))
    assert "\ufffd" in _stream(tok, ids, n, skip=False)

    tt_platform._install_tt_mistral_detok_patch()

    text = _stream(tok, ids, n, skip=False)
    assert "\ufffd" not in text
    assert text == tok.decode(ids[n:], skip_special_tokens=False)
    assert text.count("[TOOL_CALLS]") == 4
    for c in SPLIT_TEXT.split():
        assert text.count(c) == 2
    # the True branch is upstream's own
    assert _stream(tok, ids, n, skip=True) == tok.decode(ids[n:])


def test_tekken_pieces_unchanged_without_a_split_character(tekken_dir):
    tok = _load(tekken_dir)
    ids = tok.encode("plain ascii text", add_special_tokens=False)
    ids = [_special(tok, "[INST]"), *ids, _special(tok, "</s>")]
    before = {s: tok.convert_ids_to_tokens(ids, s) for s in (False, True)}
    tt_platform._install_tt_mistral_detok_patch()
    after = {s: tok.convert_ids_to_tokens(ids, s) for s in (False, True)}
    assert after == before


def test_tekken_special_tokens_all_kept(tekken_dir):
    """every special id keeps upstream's piece, also when the call switches to
    byte pieces"""
    tok = _load(tekken_dir)
    specials = [_special(tok, p) for p in ("[INST]", "[/INST]", "</s>", "[TOOL_CALLS]")]
    split = tok.encode("🧗", add_special_tokens=False)
    upstream = tok.convert_ids_to_tokens(specials, False)
    tt_platform._install_tt_mistral_detok_patch()
    got = tok.convert_ids_to_tokens(specials + split, False)
    assert got[: len(specials)] == upstream
    assert len(split) > 1 and all(isinstance(p, bytes) for p in got[len(specials) :])
    # convert_tokens_to_string keeps only the special tokens a parser reads
    # ([TOOL_CALLS] here), with string pieces and with byte pieces alike
    assert tok.convert_tokens_to_string(upstream) == "[TOOL_CALLS]"
    assert tok.convert_tokens_to_string(got) == "[TOOL_CALLS]🧗"


def test_tekken_real_replacement_character_kept(tekken_dir):
    tok = _load(tekken_dir)
    ids, n = _case(tok)
    real = tok.encode(" a \ufffd b", add_special_tokens=False)
    ids = ids + real
    tt_platform._install_tt_mistral_detok_patch()
    text = _stream(tok, ids, n, skip=False)
    assert text.endswith(" a \ufffd b")
    assert text.count("\ufffd") == 1


def test_non_tekken_tokenizer_unchanged(spm_dir):
    tok = _load(spm_dir)
    ids, n = _case(tok)
    before = (
        [tok.convert_ids_to_tokens(ids, s) for s in (False, True)],
        [_stream(tok, ids, n, s) for s in (False, True)],
    )
    tt_platform._install_tt_mistral_detok_patch()
    after = (
        [tok.convert_ids_to_tokens(ids, s) for s in (False, True)],
        [_stream(tok, ids, n, s) for s in (False, True)],
    )
    assert after == before


def test_patch_skipped_when_upstream_changes_shape(monkeypatch):
    import vllm.tokenizers.mistral as mistral

    def convert_ids_to_tokens(self, ids, skip_special_tokens=False):
        return [self.tokenizer.id_to_piece(i) for i in ids]  # no lossy branch

    monkeypatch.setattr(
        mistral.MistralTokenizer, "convert_ids_to_tokens", convert_ids_to_tokens
    )
    tt_platform._install_tt_mistral_detok_patch()
    assert mistral.MistralTokenizer.convert_ids_to_tokens is convert_ids_to_tokens
    assert not hasattr(mistral, "_tt_original_convert_ids_to_tokens")

    monkeypatch.delattr(mistral, "tekken_convert_ids_to_tokens")
    tt_platform._install_tt_mistral_detok_patch()
    assert not hasattr(mistral, "_tt_original_convert_ids_to_tokens")


def test_install_is_idempotent():
    import vllm.tokenizers.mistral as mistral

    tt_platform._install_tt_mistral_detok_patch()
    patched = mistral.MistralTokenizer.convert_ids_to_tokens
    tt_platform._install_tt_mistral_detok_patch()
    assert mistral.MistralTokenizer.convert_ids_to_tokens is patched
    assert mistral._tt_original_convert_ids_to_tokens is not patched
