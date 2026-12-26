# vLLM CPU inference benchmark

This experiment checks whether delaying prompt scoring until the first requested row reduces end-to-end generation latency on the standalone ARM CPU runner. It does not benchmark GPU or x86 inference.

Use [Compare CPU prompt scoring](https://github.com/ilovemiku520/vllm-cpu-bench/actions/workflows/compare.yml) to rerun the comparison from the Actions tab. The workflow uses a standard Ubuntu 24.04 ARM runner, read-only repository access, an official vLLM wheel and a public model. No credentials or private data are needed. It verifies the worker and test source before applying [the candidate diff](candidate.patch).

The candidate is based on [vLLM 6b99048](https://github.com/vllm-project/vllm/commit/6b9904885c0cde4547f3b005db0d92d92fb9ef41). The [ARM wheel build](https://wheels.vllm.ai/20a55dfe0f4bf30a7a519990d9515922264f5772/cpu/vllm/) has identical worker and test sources. Each leg starts a fresh process. The order is original, patched, patched, original. All timing samples include the full synchronous call to `LLM.generate`, after warmup. Each leg checks the output token IDs and prompt scores, including padding, top candidates and ranks. The test suite must reproduce the unneeded projection before the change and pass afterwards.

The primary workload is suffix scoring in a chunked prompt. Full scoring and ordinary generation are controls. The mixed workload checks that a request needing scores is never skipped. Inspect the run log for raw observations. Hardware, shared-host noise, and the prompt and model shape can all affect the results.
