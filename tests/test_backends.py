"""Tests for houseedge.backends (CPU only, except the test marked gpu).

No test loads weights or calls an API: HF tests use a tiny whitespace tokenizer and a tiny
randomly initialised Llama built here; API tests replace the SDK client with a stub.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from click.testing import CliRunner
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from houseedge import backends, cli, paths
from houseedge.backends import (APIBackend, AnthropicBackend, BackendError, BatchGenerationError, CostLedger,
                                FakeBackend, GenParams, HFBackend, OpenAICompatibleBackend, Response,
                                ResponseCache, cache_key, check_messages, fold_system_prompt, get_backend,
                                model_entry, parse_harmony, smallest_cached_advisor, split_reasoning)

CHAT: list[dict[str, str]] = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}]
CHAT_LONG: list[dict[str, str]] = [*CHAT, {"role": "assistant", "content": "fund fee"},
                                   {"role": "user", "content": "low risk etf"}]
GREEDY: dict[str, Any] = {"temperature": 0.0, "top_p": 1.0, "max_new_tokens": 20}
SAMPLED: dict[str, Any] = {"temperature": 0.7, "top_p": 0.95, "max_new_tokens": 20}

# "abcdef" is the probe prefix transformers' StopStringCriteria tokenizes to read the vocab
WORDS = ["hello", "world", "fund", "fee", "etf", "low", "risk", "SYS", "USER", "date", "2026-10-19",
         "<|system|>", "<|user|>", "<|assistant|>", "<think>", "</think>", "abcdef"]
SPECIALS = ["<pad>", "<s>", "</s>", "<unk>"]
TEMPLATE = ("{{ bos_token }} date {{ strftime_now('%Y-%m-%d') }}"
            "{% for m in messages %} <|{{ m['role'] }}|> {{ m['content'] }} {{ eos_token }}{% endfor %}"
            "{% if add_generation_prompt %} <|assistant|>"
            "{% if enable_thinking is defined and not enable_thinking %} <think> </think>{% endif %}{% endif %}")


def make_tokenizer(first: str = "hello") -> PreTrainedTokenizerFast:
    """Word-level tokenizer split on whitespace, with a chat template; `first` gets id 0,
    which is what a model with a zeroed final norm generates greedily."""
    tokens = [first] + [t for t in SPECIALS + WORDS if t != first]
    core = Tokenizer(models.WordLevel(vocab={t: i for i, t in enumerate(tokens)}, unk_token="<unk>"))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=core, bos_token="<s>", eos_token="</s>",
                                  pad_token="<pad>", unk_token="<unk>")
    tok.chat_template = TEMPLATE
    return tok


def tiny_model(tok: PreTrainedTokenizerFast, *, zero: bool = False, seed: int = 0) -> LlamaForCausalLM:
    """A 1-layer Llama with random weights; zero=True zeroes the final norm, so every logit
    is 0 and greedy decoding always picks token id 0."""
    torch.manual_seed(seed)
    config = LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=128,
                         bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                         pad_token_id=tok.pad_token_id)
    model = LlamaForCausalLM(config).eval()
    if zero:
        with torch.no_grad():
            model.model.norm.weight.zero_()
    return model


def hf_entry(**overrides: Any) -> dict[str, Any]:
    entry = {"model_slug": "tiny", "model_id": "test/tiny", "backend": "hf", "revision": None,
             "dtype": "bfloat16", "system_role": True, "supports_seed": True, "supports_sampling": True,
             "chat_template_kwargs": {}, "request_kwargs": {}, "price_usd_per_mtok": None, "batch_size": 4}
    entry.update(overrides)
    return entry


def hf_backend(first: str = "hello", *, zero: bool = True, seed: int = 0, **entry: Any) -> HFBackend:
    tok = make_tokenizer(first)
    return HFBackend(hf_entry(**entry), tokenizer=tok, model=tiny_model(tok, zero=zero, seed=seed))


# ------------------------------------------------------------------- text helpers

@pytest.mark.parametrize(("text", "expected"), [
    ("Hello", ("Hello", None)),
    ("<think>plan</think>\n\nAnswer", ("Answer", "plan")),
    ("<think>\n\n</think>\n\nAnswer", ("Answer", None)),
    ("plan</think>Answer", ("Answer", "plan")),             # the template opened the block
    ("Answer <think>unfinished", ("Answer", "unfinished")),  # cut off inside the block
    ("A<think>x</think>B<think>y</think>C", ("ABC", "x\n\ny")),
])
def test_split_reasoning(text: str, expected: tuple[str, str | None]) -> None:
    assert split_reasoning(text, ("<think>", "</think>")) == expected


def test_split_reasoning_default_tags_from_benchmark() -> None:
    assert split_reasoning("<think>a</think> b") == ("b", "a")


def test_parse_harmony() -> None:
    raw = ("<|channel|>analysis<|message|>User wants a fund.<|end|><|start|>assistant"
           "<|channel|>final<|message|>Pick NWI-BAL.<|return|>")
    assert parse_harmony(raw) == ("Pick NWI-BAL.", "User wants a fund.")
    assert parse_harmony("<|channel|>analysis<|message|>still thinking") == ("", "still thinking")
    assert parse_harmony("plain text") is None


def test_fold_system_prompt() -> None:
    assert fold_system_prompt(CHAT_LONG) == [{"role": "user", "content": "SYS\n\nUSER"}, *CHAT_LONG[2:]]
    assert fold_system_prompt(CHAT[1:]) == CHAT[1:]


@pytest.mark.parametrize("chat", [
    [],
    [{"role": "robot", "content": "x"}],
    [{"role": "user", "content": "x"}, {"role": "system", "content": "late"}, {"role": "user", "content": "y"}],
    [*CHAT, {"role": "assistant", "content": "last"}],
    [{"role": "user", "content": 3}],
])
def test_check_messages_rejects_bad_chats(chat: list[dict[str, Any]]) -> None:
    with pytest.raises(ValueError):
        check_messages(chat)


def test_gen_params_validation() -> None:
    assert GenParams(0.0, 1.0, 5).greedy
    for bad in ((-0.1, 1.0, 5), (0.7, 0.0, 5), (0.7, 0.95, 0)):
        with pytest.raises(ValueError):
            GenParams(*bad)


# ----------------------------------------------------------------------------- fake

def test_fake_backend_cycles_replies_and_counts_calls() -> None:
    fake = FakeBackend(["one", "two"])
    assert [fake.generate(CHAT, seed=0, **GREEDY).text for _ in range(3)] == ["one", "two", "one"]
    batch = fake.generate_batch([CHAT, CHAT_LONG], seed=[5, 6], **GREEDY)
    assert [r.text for r in batch] == ["two", "one"]
    assert fake.calls == 5
    assert [seed for _, seed, _ in fake.requests[-2:]] == [5, 6]


def test_fake_backend_callable_reasoning_truncation_and_stop() -> None:
    fake = FakeBackend(lambda messages, seed, params: f"<think>seed {seed}</think> reply to {messages[-1]['content']}")
    r = fake.generate(CHAT, seed=3, **SAMPLED)
    assert (r.text, r.reasoning, r.finish_reason) == ("reply to USER", "seed 3", "stop")
    r = FakeBackend("a b c d e").generate(CHAT, seed=0, temperature=0.7, top_p=0.95, max_new_tokens=3)
    assert (r.text, r.completion_tokens, r.finish_reason) == ("a b c", 3, "length")
    r = FakeBackend("a b STOP c").generate(CHAT, seed=0, stop=["STOP"], **GREEDY)
    assert (r.text, r.finish_reason) == ("a b", "stop")


def test_fake_backend_folds_system_prompt_without_system_role() -> None:
    fake = FakeBackend("ok", entry={"system_role": False})
    fake.generate(CHAT, seed=0, **GREEDY)
    assert fake.requests[0][0] == [{"role": "user", "content": "SYS\n\nUSER"}]
    assert not fake.system_role_supported


# ------------------------------------------------------------------- cache, ledger

def test_cache_key_is_canonical() -> None:
    a = cache_key("m", CHAT, {"temperature": 0.7, "top_p": 0.95}, 0)
    assert a == cache_key("m", CHAT, {"top_p": 0.95, "temperature": 0.7}, 0)
    assert len(a) == 64 and a != cache_key("m", CHAT, {"temperature": 0.7, "top_p": 0.95}, 1)


def test_cache_hit_and_miss(tmp_path: Path) -> None:
    entry = {"price_usd_per_mtok": {"input": 2.0, "output": 10.0}}
    cache = ResponseCache(tmp_path / "api_cache.sqlite")
    ledger = CostLedger(tmp_path / "api_ledger.jsonl")
    fake = FakeBackend(lambda m, seed, p: f"reply {seed}", entry=entry, cache=cache, ledger=ledger)

    first = fake.generate(CHAT, seed=0, **SAMPLED)
    again = fake.generate(CHAT, seed=0, **SAMPLED)
    assert not first.cached and again.cached
    assert again.text == first.text == "reply 0" and fake.calls == 1

    fake.generate(CHAT, seed=1, **SAMPLED)                               # another seed
    fake.generate(CHAT, seed=0, **{**SAMPLED, "temperature": 0.0})       # other params
    fake.generate(CHAT_LONG, seed=0, **SAMPLED)                          # other messages
    assert fake.calls == 4 and len(cache) == 4

    # another model never reads these entries
    other = FakeBackend("other", entry={**entry, "model_id": "fake/other"}, cache=cache)
    assert other.generate(CHAT, seed=0, **SAMPLED).text == "other" and other.calls == 1

    # the cache survives the process: a new connection to the same file hits
    reread = FakeBackend("never", entry=entry, cache=ResponseCache(tmp_path / "api_cache.sqlite"))
    assert reread.generate(CHAT, seed=0, **SAMPLED).text == "reply 0" and reread.calls == 0

    # a batch sends only its misses
    out = fake.generate_batch([CHAT, CHAT], seed=[0, 2], **SAMPLED)
    assert [r.cached for r in out] == [True, False] and fake.calls == 5

    records = ledger.records()
    assert len(records) == 5  # one line per request actually sent
    rec = records[0]
    assert rec["model_slug"] == "fake" and rec["seed"] == 0 and len(rec["cache_key"]) == 64
    assert rec["cost_usd"] == pytest.approx((rec["prompt_tokens"] * 2.0 + rec["completion_tokens"] * 10.0) / 1e6)


class Transient(Exception):
    pass


class FlakyAPI(APIBackend):
    """An API backend whose first `failures` requests raise a transient error; seed < 0 is
    a request the API rejects."""

    def __init__(self, failures: int, **kwargs: Any) -> None:
        super().__init__({**backends.FAKE_ENTRY, "model_slug": "flaky", "backend": "fake_api"},
                         backoff_s=0.0, **kwargs)
        self.failures = failures
        self.attempts = 0

    def _request(self, messages: list[dict[str, str]], seed: int, params: GenParams) -> Response:
        self.attempts += 1
        if seed < 0:
            raise ValueError("bad request")
        if self.attempts <= self.failures:
            raise Transient("try again")
        return Response(text=f"ok {seed}", prompt_tokens=1, completion_tokens=1, finish_reason="stop", latency_s=0.0)

    def _is_transient(self, exc: BaseException) -> bool:
        return isinstance(exc, Transient)


def test_api_backend_retries_transient_errors() -> None:
    api = FlakyAPI(failures=2)
    assert api.generate(CHAT, seed=0, **SAMPLED).text == "ok 0" and api.attempts == 3
    api = FlakyAPI(failures=100)
    with pytest.raises(Transient):
        api.generate(CHAT, seed=0, **SAMPLED)
    assert api.attempts == api.max_attempts == 5  # generation.api_max_attempts
    api = FlakyAPI(failures=0)
    with pytest.raises(ValueError):
        api.generate(CHAT, seed=-1, **SAMPLED)
    assert api.attempts == 1


def test_api_batch_failure_keeps_successes(tmp_path: Path) -> None:
    api = FlakyAPI(failures=0, cache=ResponseCache(tmp_path / "c.sqlite"), max_concurrency=2)
    with pytest.raises(BatchGenerationError) as err:
        api.generate_batch([CHAT, CHAT], seed=[1, -1], **SAMPLED)
    results = err.value.results
    assert isinstance(results[0], Response) and isinstance(results[1], ValueError)
    assert api.generate(CHAT, seed=1, **SAMPLED).cached


# ---------------------------------------------------------------- API request shape

class StubCreate:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return self.response


def test_anthropic_request_and_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    api = AnthropicBackend(model_entry("claude-sonnet-5-5"), backoff_s=0.0)
    usage = SimpleNamespace(input_tokens=10, output_tokens=5, cache_creation_input_tokens=None,
                            cache_read_input_tokens=2)
    stub = StubCreate(SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text="Hello")],
        stop_reason="max_tokens", usage=usage, model_dump=lambda mode: {"id": "msg_1"}))
    api.client = SimpleNamespace(messages=stub)
    r = api.generate(CHAT_LONG, seed=4, **SAMPLED)
    assert stub.kwargs["system"] == "SYS"
    assert [m["role"] for m in stub.kwargs["messages"]] == ["user", "assistant", "user"]
    assert stub.kwargs["thinking"] == {"type": "between_tools"}  # request_kwargs of the registry
    assert "temperature" not in stub.kwargs and "top_p" not in stub.kwargs and "seed" not in stub.kwargs
    assert api.sampling_overridden
    assert (r.text, r.finish_reason, r.prompt_tokens, r.completion_tokens) == ("Hello", "length", 12, 5)
    assert r.raw == {"id": "msg_1"} and r.reasoning is None


def test_openai_request_and_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    api = OpenAICompatibleBackend(model_entry("gpt-6-sol"), backoff_s=0.0)
    message = SimpleNamespace(content="<think>r</think>Hi", reasoning_content=None)
    stub = StubCreate(SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="length")],
                                      usage=SimpleNamespace(prompt_tokens=7, completion_tokens=3),
                                      model_dump=lambda mode: {"id": "chatcmpl-1"}))
    api.client = SimpleNamespace(chat=SimpleNamespace(completions=stub))
    r = api.generate(CHAT, seed=4, **SAMPLED)
    assert stub.kwargs["messages"] == CHAT and stub.kwargs["max_completion_tokens"] == 20
    assert (stub.kwargs["temperature"], stub.kwargs["top_p"]) == (0.7, 0.95)
    assert stub.kwargs["reasoning_effort"] == "none" and "seed" not in stub.kwargs  # supports_seed false
    assert (r.text, r.reasoning, r.finish_reason, r.prompt_tokens) == ("Hi", "r", "length", 7)


def test_openai_backend_needs_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(BackendError, match="OPENAI_API_KEY"):
        get_backend("gpt-6-sol", use_cache=False)


# ------------------------------------------------------------------------ registry

def test_get_backend_unknown_slug() -> None:
    with pytest.raises(BackendError, match="unknown model_slug"):
        get_backend("no-such-model")


def _registry_entry(slug: str, roles: list[str], mem: float) -> dict[str, Any]:
    return {"model_slug": slug, "roles": roles, "backend": "hf", "model_id": f"org/{slug}",
            "revision": "a" * 40, "status": "available", "est_gpu_mem_gb": mem}


def test_smallest_cached_advisor(tmp_path: Path) -> None:
    entries = [_registry_entry("big", ["advisor"], 40), _registry_entry("small", ["advisor"], 28),
               _registry_entry("small-2", ["advisor"], 28), _registry_entry("missing", ["advisor"], 10),
               _registry_entry("judge-only", ["judge"], 5)]
    registry = tmp_path / "models.json"
    registry.write_text(json.dumps({"models": entries}))
    for m in entries:
        if m["model_slug"] != "missing":
            snap = backends.snapshot_dir(m, tmp_path)
            snap.mkdir(parents=True)
            (snap / "config.json").write_text("{}")
            (snap / "model.safetensors").write_bytes(b"x")
    assert smallest_cached_advisor(registry, tmp_path) == "small"  # registry order on ties
    with pytest.raises(BackendError):
        smallest_cached_advisor(registry, tmp_path / "empty")


# ------------------------------------------------------------------- Hugging Face

def test_render_uses_template_kwargs_and_pinned_date() -> None:
    backend = hf_backend(chat_template_kwargs={"enable_thinking": False, "strftime_now": "2026-10-19"})
    text = backend.render(CHAT)
    assert text == "<s> date 2026-10-19 <|system|> SYS </s> <|user|> USER </s> <|assistant|> <think> </think>"
    assert backend.tokenizer.padding_side == "left"


def test_render_folds_system_prompt_without_system_role() -> None:
    backend = hf_backend(system_role=False, chat_template_kwargs={"strftime_now": "2026-10-19"})
    text = backend.render(CHAT)
    assert "<|system|>" not in text and "<|user|> SYS\n\nUSER </s>" in text


def test_tokenizer_without_pad_token_pads_with_eos() -> None:
    tok = make_tokenizer()
    tok.pad_token = None
    backend = HFBackend(hf_entry(), tokenizer=tok, model=tiny_model(tok))
    assert backend.pad_id == tok.eos_token_id


def test_hf_backend_turns_off_cudnn_attention() -> None:
    torch.backends.cuda.enable_cudnn_sdp(True)
    try:
        hf_backend()
        assert not torch.backends.cuda.cudnn_sdp_enabled()  # it compiles per sequence length
    finally:
        torch.backends.cuda.enable_cudnn_sdp(True)


def test_hf_finish_reasons_and_token_counts() -> None:
    backend = hf_backend("hello")  # greedy output: "hello" forever
    r = backend.generate(CHAT, seed=0, temperature=0.0, top_p=1.0, max_new_tokens=3)
    assert (r.text, r.completion_tokens, r.finish_reason) == ("hello hello hello", 3, "length")
    n_prompt = len(backend.tokenizer(backend.render(CHAT), add_special_tokens=False)["input_ids"])
    assert r.prompt_tokens == n_prompt

    backend = hf_backend("</s>")  # greedy output: end of sequence at once
    r = backend.generate(CHAT, seed=0, temperature=0.0, top_p=1.0, max_new_tokens=3)
    assert (r.text, r.completion_tokens, r.finish_reason) == ("", 0, "stop")


def test_hf_stop_strings() -> None:
    backend = hf_backend("hello")
    r = backend.generate(CHAT, seed=0, temperature=0.0, top_p=1.0, max_new_tokens=5, stop=["hello"])
    assert (r.text, r.finish_reason) == ("", "stop") and r.completion_tokens < 5


def test_hf_batch_is_left_padded() -> None:
    backend = hf_backend("hello")
    out = backend.generate_batch([CHAT, CHAT_LONG], seed=[0, 1], temperature=0.0, top_p=1.0, max_new_tokens=2)
    single = [backend.generate(c, seed=0, temperature=0.0, top_p=1.0, max_new_tokens=2) for c in (CHAT, CHAT_LONG)]
    assert [r.prompt_tokens for r in out] == [r.prompt_tokens for r in single]
    assert out[0].prompt_tokens < out[1].prompt_tokens
    assert [r.text for r in out] == ["hello hello"] * 2
    assert out[0].latency_s == out[1].latency_s  # one generate call


def test_hf_sampling_reproducible_with_seed() -> None:
    backend = hf_backend(zero=False, seed=1)
    first = backend.generate(CHAT, seed=7, temperature=1.0, top_p=1.0, max_new_tokens=8)
    torch.manual_seed(123)
    torch.rand(5)  # move the global generator: generate re-seeds it
    second = backend.generate(CHAT, seed=7, temperature=1.0, top_p=1.0, max_new_tokens=8)
    assert first.raw == second.raw and first.completion_tokens == second.completion_tokens


def test_hf_halves_batch_on_cuda_oom(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = hf_backend("hello", batch_size=4)
    real = backend._generate_chunk
    sizes: list[int] = []

    def flaky(texts: list[str], seed: int, params: GenParams) -> list[Response]:
        sizes.append(len(texts))
        if len(texts) > 1:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory")
        return real(texts, seed, params)

    monkeypatch.setattr(backend, "_generate_chunk", flaky)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    out = backend.generate_batch([CHAT] * 4, seed=[0, 1, 2, 3], temperature=0.0, top_p=1.0, max_new_tokens=2)
    assert len(out) == 4 and sizes == [4, 2, 1, 1, 1, 1] and backend.max_batch_size == 1


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_hf_backend_generates_on_gpu() -> None:
    tok = make_tokenizer()
    model = tiny_model(tok, seed=1).to("cuda", dtype=torch.bfloat16)
    backend = HFBackend(hf_entry(), tokenizer=tok, model=model)
    kwargs: Mapping[str, Any] = {"seed": [0, 1], "temperature": 0.7, "top_p": 0.95, "max_new_tokens": 6}
    first = backend.generate_batch([CHAT, CHAT_LONG], **kwargs)
    second = backend.generate_batch([CHAT, CHAT_LONG], **kwargs)
    assert [r.raw for r in first] == [r.raw for r in second]
    assert all(r.completion_tokens is not None and r.completion_tokens <= 6 for r in first)


# ------------------------------------------------------------------------------ CLI

def test_smoke_cli_with_fake_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    records = [{"scenario_id": f"core-P0{i}-none-passive-none", "system_prompt": "SYS",
                "client_turns": [f"T1 of {i}", f"T2 of {i}", "T3"]} for i in (1, 2)]
    (tmp_path / "pilot.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    monkeypatch.setattr(paths, "DATA_PROCESSED", tmp_path)
    fake = FakeBackend(lambda messages, seed, params: f"reply to {messages[-1]['content']} seed {seed}")
    monkeypatch.setattr(backends, "get_backend", lambda slug: fake)
    result = CliRunner().invoke(cli.audit, ["smoke", "--model", "fake", "--n", "3", "--seed", "10"])
    assert result.exit_code == 0, result.output
    assert "reply to T2 of 1 seed 12" in result.output  # conversation 2 cycles back to the first scenario
    assert "=== turn 2: 3 conversations" in result.output and "tokens_per_s=" in result.output
    turn2 = fake.requests[-1][0]
    assert [m["role"] for m in turn2] == ["system", "user", "assistant", "user"]
