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
    "suffix": [(1536, 1408)],
    "dense": [(1536, 0)],
    "generate": [(1536, None)],
    "mixed": [(128, 0), (512, 384), (128, None)],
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


def check_mixed_batch():
    """Force two requests into one step independently of scheduler policy."""
    import numpy as np
    import torch
    from vllm import SamplingParams
    from vllm.v1.worker.cpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.cpu.logprob import CPUPromptLogprobsWorker

    device = torch.device("cpu")
    batch = InputBatch.make_dummy(2, 4, InputBuffers(2, 4, device))
    batch.req_ids = ["now", "later"]
    lengths = np.array([2, 4], dtype=np.int32)
    batch.prefill_len_np[:] = lengths
    worker = CPUPromptLogprobsWorker(2, device)
    worker.add_request("now", 0, SamplingParams(prompt_logprobs=1))
    worker.add_request(
        "later", 1, SamplingParams(prompt_logprobs=2, prompt_logprob_start=2)
    )
    scores = worker.compute_prompt_logprobs(
        lambda states: states,
        torch.tensor([[4.0, 3.0, 2.0, 1.0]] * 4),
        batch,
        torch.tensor([[0, 3, 0, 0, 0], [1, 2, 3, 0, 0]], dtype=torch.int32),
        torch.zeros(2, dtype=torch.int32),
        lengths,
    )
    assert list(scores) == ["now"]
    assert scores["now"].logprob_token_ids.tolist() == [[3, 0]]
    assert not worker.in_progress_prompt_logprobs["later"]
    print("PASS: Mixed step with different offsets and top-k widths")


def run(leg, work):
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.platforms import current_platform
    from vllm.v1.engine.core_client import InprocClient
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
        # Keep the CPU worker in its own process for OpenMP.
        distributed_executor_backend="mp",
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
    assert isinstance(llm.llm_engine.engine_core, InprocClient)
    assert config.parallel_config.distributed_executor_backend == "mp"
    print("SCHEDULING InprocClient, separate CPU worker")
    assert config.scheduler_config.enable_chunked_prefill
    assert config.scheduler_config.max_num_batched_tokens == 256
    assert not config.cache_config.enable_prefix_caching
    rng = random.Random(8285)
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
            del result
            assert outputs.setdefault(name, digest) == digest, (leg, name, iteration)
            if iteration >= 0:
                times[name].append(elapsed)
    check_mixed_batch()
    data = {"leg": leg, "ns": times, "outputs": outputs}
    print("MEASURED", json.dumps(data))
    (work / f"{leg}.json").write_text(json.dumps(data))


def compare(work):
    data = [json.loads((work / f"{leg}.json").read_text()) for leg in LEGS]
    for other in data[1:]:
        assert data[0]["outputs"] == other["outputs"], other["leg"]
    print("PASS: Exact generated IDs, prompt candidate IDs, padding, ranks and scores.")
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
