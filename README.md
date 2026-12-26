# vLLM CPU inference benchmark

This benchmark measures end-to-end latency for scoring a suffix of a chunked prompt with the standalone vLLM CPU runner. The [candidate patch](candidate.patch) avoids the LM head and vocabulary scoring for prompt chunks where no eligible request has reached its first requested row. It still processes the transformer layers for those chunks.

## Results

The table reports median wall time per synchronous `LLM.generate` call, including request submission and output processing. Positive percentages mean lower latency relative to the original. Each run uses four fresh processes in the order original (A1), patched (B1), patched (B2), original (A2). Each process does two warmups and seven timed iterations per case in a deterministic shuffled order. The first reduction compares the pooled medians of 14 measurements per variant. The last two columns compare separate pairs to show run-to-run variation.

| Run | Case | Base ms | Patch ms | Reduction | A1 vs B1 | A2 vs B2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| prompt-1024 | suffix | 2558.4 | 2191.6 | 14.3% | 13.6% | 15.4% |
| prompt-1024 | dense | 2568.0 | 2553.6 | 0.6% | -0.2% | 1.5% |
| prompt-1024 | generate | 2066.4 | 2063.3 | 0.1% | -0.5% | 0.8% |
| prompt-1024 | mixed | 886.2 | 886.0 | 0.0% | -4.7% | 1.4% |
| prompt-1024 | boundary | 1271.9 | 1147.9 | 9.7% | 9.3% | 10.0% |
| prompt-1536 | suffix | 3974.2 | 3353.4 | 15.6% | 15.8% | 15.7% |
| prompt-1536 | dense | 3976.5 | 3962.0 | 0.4% | 0.3% | 0.4% |
| prompt-1536 | generate | 3241.8 | 3225.7 | 0.5% | 0.9% | 0.3% |
| prompt-1536 | mixed | 1733.1 | 1609.6 | 7.1% | 7.1% | 7.4% |
| prompt-1536 | boundary | 1257.7 | 1121.4 | 10.8% | 11.2% | 10.5% |

- [First run](https://github.com/ilovemiku520/vllm-cpu-bench/actions/runs/51996718136/job/160767182549) used [this script](https://github.com/ilovemiku520/vllm-cpu-bench/blob/3c839fecfa9bf1dafdcfb881b74e30deb6e03766/bench.py) with seed 1928, a 1,024-token prompt and `prompt_logprob_start=960`. See [nanoseconds and output digests](results/prompt-1024.json) and [test output](results/prompt-1024.txt).
- [Second run](https://github.com/ilovemiku520/vllm-cpu-bench/actions/runs/51998699718/job/160773569222) used [this script](https://github.com/ilovemiku520/vllm-cpu-bench/blob/276b146c4d3d24b31e721694a027b2e490df91f2/bench.py) with seed 8285, a 1,536-token prompt and `prompt_logprob_start=1408`. It releases each result outside the timed interval. See [nanoseconds and output digests](results/prompt-1536.json) and [test output](results/prompt-1536.txt).

The first attempt at the longer case [stopped on an output mismatch](https://github.com/ilovemiku520/vllm-cpu-bench/actions/runs/51998128228/job/160771692927) between repeats of the **original** worker on the mixed input before any patched timings. No measurements from that job are used. In the completed longer run, both variants use [deterministic offline scheduling](https://github.com/vllm-project/vllm/blob/6b9904885c0cde4547f3b005db0d92d92fb9ef41/docs/usage/reproducibility.md) with `VLLM_ENABLE_V1_MULTIPROCESSING=0` and the separate `mp` CPU executor for OpenMP. The shorter run uses the default scheduler configuration. Both use identical equality checks. Compare variants within each job. The jobs differ in inputs and scheduling.

The suffix case requests prompt logprobs with top-k 1. The dense case starts at zero. The generation control omits prompt scores. The boundary case uses 513 tokens with offset 256. The mixed cases use three requests with different offsets or scoring disabled. Their shapes differ between runs. The second run also exercises a forced mixed worker step with different top-k widths outside the timed interval.

Within each run, every iteration must match on generated token IDs, prompt candidate IDs, scores, ranks and padding. Detokenization is off, so the decoded-token fields included in the fingerprints do not validate decoded text. The synthetic prompts, small model, shared runner and single output token limit generalization. The measurements do not cover HTTP overhead, GPU or x86 inference.

## Reproduce

The [workflow](.github/workflows/compare.yml) runs `bash run.sh` on a standard GitHub Ubuntu 24.04 Arm runner. Both completed jobs used four Neoverse-N2 vCPUs with three OpenMP threads, Python 3.13.13 and PyTorch 2.14.0+cpu. Select **Run workflow** on [Compare CPU prompt scoring](https://github.com/ilovemiku520/vllm-cpu-bench/actions/workflows/compare.yml) for the longer prompt. The linked job commits retain both configurations. Use `python report.py` with the standard library to regenerate the table from the recorded samples. The arithmetic is also checked in [Timing.lean](results/Timing.lean) using Lean 4.19.0.

The original worker matches [vLLM 6b99048](https://github.com/vllm-project/vllm/commit/6b9904885c0cde4547f3b005db0d92d92fb9ef41). Both completed jobs use the [official CPU wheel](https://wheels.vllm.ai/20a55dfe0f4bf30a7a519990d9515922264f5772/cpu/vllm/) built from `20a55dfe0f4bf30a7a519990d9515922264f5772` and check source hashes before and after applying the diff. The first job tested the patch before commit. The second fetches the worker and test from [the signed commit](https://github.com/ilovemiku520/vllm/commit/961f10177630e74171377d51614b8f5de2eed522) and requires byte-for-byte matches to the patched files. This uses the wheel's compiled dependencies without rebuilding vLLM.

The model is [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) with FP32, eager execution, a 256-token batch budget, chunked prefill, prefix caching disabled and one greedy output token. The harness asserts selection of the standalone CPU runner. Each test invocation runs the same CPU logprob test file with `--noconftest`. Only the new chunk-boundary case should fail on the original worker.

OpenAI Codex assisted with the patch, tests and benchmark.
