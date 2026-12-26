"""Paired wall-clock measurements using the public LLM.generate API."""

import hashlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REV = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
LEGS = ["A1", "B1", "B2", "A2"]
# Each tuple is (prompt length, first scored row). None disables prompt scores.
CASES = {
    "suffix": [(1024, 960)],
    "dense": [(1024, 0)],
    "generate": [(1024, None)],
    "mixed": [(128, 100), (128, 0), (128, None)],
    "boundary": [(513, 256)],
}


def prepare(work):
    from huggingface_hub import snapshot_download

    snapshot_download(
        MODEL,
        revision=REV,
        local_dir=work / "model",
        allow_patterns=[
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "merges.txt",
            "vocab.json",
        ],
    )


def fingerprint(outputs, specs):
    records = []
    for output, (length, start) in zip(outputs, specs, strict=True):
        assert output.finished and len(output.outputs[0].token_ids) == 1
        assert len(output.prompt_token_ids) == length
        rows = output.prompt_logprobs
        if start is None:
            assert rows is None
        else:
            assert len(rows) == length
            assert all(row is None for row in rows[: start + 1])
            assert all(row for row in rows[start + 1 :])
            rows = [
                None
                if row is None
                else [
                    (key, value.rank, value.logprob, value.decoded_token)
                    for key, value in row.items()
                ]
                for row in rows
            ]
        records.append((list(output.outputs[0].token_ids), rows))
    return hashlib.sha256(json.dumps(records, allow_nan=False).encode()).hexdigest()


def run(leg, work):
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.platforms import current_platform
    from vllm.v1.worker.cpu import logprob

    assert (
        current_platform.is_cpu()
        and current_platform.uses_standalone_cpu_model_runner()
    )
    worker = hashlib.sha256(Path(logprob.__file__).read_bytes()).hexdigest()
    assert (
        worker
        == {
            "A": "92dae962250969102f78a1852d2d9a3717df4e1bed3c601255e36f20b6276e61",
            "B": "7c1a68064539b8dd4af3c56ef6c42c50437c26c2428e077089663a8c558c33cd",
        }[leg[0]]
    )
    print(
        "RUNTIME",
        leg,
        worker,
        platform.machine(),
        platform.python_version(),
        torch.__version__,
        vllm.__version__,
        os.getenv("OMP_NUM_THREADS"),
    )
    llm = LLM(
        model=str(work / "model"),
        dtype="float32",
        enforce_eager=True,
        max_model_len=2048,
        max_num_seqs=4,
        max_num_batched_tokens=256,
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=536870912,
        seed=0,
        disable_log_stats=True,
    )
    config = llm.llm_engine.vllm_config
    assert config.scheduler_config.enable_chunked_prefill
    assert config.scheduler_config.max_num_batched_tokens == 256
    assert not config.cache_config.enable_prefix_caching
    rng = random.Random(1928)
    requests = {}
    for name, specs in CASES.items():
        prompts = []
        params = []
        for length, start in specs:
            ids = [rng.randrange(100, 32000) for _ in range(length)]
            prompts.append({"prompt_token_ids": ids})
            params.append(
                SamplingParams(
                    temperature=0,
                    max_tokens=1,
                    ignore_eos=True,
                    prompt_logprobs=None if start is None else 1,
                    prompt_logprob_start=start,
                    detokenize=False,
                )
            )
        requests[name] = (prompts, params)

    times = {name: [] for name in CASES}
    outputs = {}
    for iteration in range(-2, 7):
        order = list(CASES)
        rng.shuffle(order)
        for name in order:
            prompts, params = requests[name]
            before = time.perf_counter_ns()
            result = llm.generate(prompts, params, use_tqdm=False)
            elapsed = time.perf_counter_ns() - before
            digest = fingerprint(result, CASES[name])
            assert outputs.setdefault(name, digest) == digest, (leg, name, iteration)
            if iteration >= 0:
                times[name].append(elapsed)
    data = {"leg": leg, "ns": times, "outputs": outputs}
    print("MEASURED", json.dumps(data))
    (work / f"{leg}.json").write_text(json.dumps(data))


def compare(work):
    data = [json.loads((work / f"{leg}.json").read_text()) for leg in LEGS]
    for other in data[1:]:
        assert data[0]["outputs"] == other["outputs"], other["leg"]
    print(
        "PASS: Exact generated IDs, prompt candidate IDs, decoded tokens, ranks and scores."
    )
    for case in CASES:
        for variant in ("A", "B"):
            samples = [t for d in data if d["leg"][0] == variant for t in d["ns"][case]]
            print("RAW_NS", case, variant, json.dumps(samples))


if __name__ == "__main__":
    leg, destination = sys.argv[1:]
    work = Path(destination)
    if leg == "prepare":
        prepare(work)
    elif leg == "compare":
        compare(work)
    else:
        assert leg in LEGS
        run(leg, work)
