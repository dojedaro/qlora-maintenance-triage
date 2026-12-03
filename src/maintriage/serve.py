"""Serve the fine-tuned model with vLLM and measure accuracy, throughput and latency.

Each stage runs in its own process, so GPU memory is fully released between them:

    python -m maintriage.serve train        --out results/serving   # QLoRA adapter (~20 min, T4)
    python -m maintriage.serve hf           --out results/serving   # baseline: transformers + 4-bit
    python -m maintriage.serve vllm-offline --out results/serving   # vLLM batch inference
    python -m maintriage.serve vllm-server  --out results/serving   # vLLM server under load

Every stage scores the same 740 held-out test reports with the same prompt and parser as the
main experiment, so speed is never reported without the accuracy that goes with it.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from maintriage.data import load_splits
from maintriage.metrics import score
from maintriage.prompts import messages, parse_answer

MAX_NEW_TOKENS = 16
CONCURRENCY = (1, 8, 32)


def summarize_latencies(latencies: list[float]) -> dict[str, float]:
    """p50 / p95 / mean latency in milliseconds."""
    ordered = sorted(latencies)

    def pct(p: float) -> float:
        index = min(len(ordered) - 1, max(0, round(p * (len(ordered) - 1))))
        return ordered[index]

    return {
        "p50_ms": round(pct(0.50) * 1000, 1),
        "p95_ms": round(pct(0.95) * 1000, 1),
        "mean_ms": round(statistics.fmean(ordered) * 1000, 1),
    }


def _test_set(seed: int = 42):
    splits = load_splits(seed=seed)
    return splits, splits.test["fault"].tolist(), splits.test["component"].tolist()


def _prompts(tokenizer, faults, labels) -> list[str]:
    return [
        tokenizer.apply_chat_template(
            messages(f, labels), tokenize=False, add_generation_prompt=True
        )
        for f in faults
    ]


def _gpu_name() -> str | None:
    import torch

    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None


def _write(out: Path, name: str, result: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def stage_train(out: Path) -> None:
    from maintriage.llm import TrainConfig, finetune

    splits, _, _ = _test_set()
    config = TrainConfig()
    stats = finetune(
        config,
        (splits.train["fault"].tolist(), splits.train["component"].tolist()),
        (splits.validation["fault"].tolist(), splits.validation["component"].tolist()),
        splits.labels,
        str(out / "adapter"),
    )
    _write(out, "train", {"train_config": config.as_dict(), "training": stats})


def stage_hf(out: Path) -> None:
    """The main experiment's inference path: transformers generate, 4-bit base + adapter."""
    from maintriage.llm import TrainConfig, load_model, load_tokenizer, predict

    splits, faults, gold = _test_set()
    model_id = TrainConfig().model_id
    tokenizer = load_tokenizer(model_id)
    model = load_model(model_id, str(out / "adapter"))
    predict(model, tokenizer, faults[:16], splits.labels)  # warm-up
    started = time.perf_counter()
    parsed, _ = predict(model, tokenizer, faults, splits.labels, batch_size=16)
    seconds = time.perf_counter() - started
    _write(
        out,
        "hf",
        {
            "engine": "transformers generate, 4-bit NF4 base + LoRA, batch 16",
            "gpu": _gpu_name(),
            "reports": len(faults),
            "seconds": round(seconds, 2),
            "reports_per_second": round(len(faults) / seconds, 1),
            "scores": score(gold, parsed),
        },
    )


def _vllm_engine_kwargs() -> dict:
    import torch

    major, _ = torch.cuda.get_device_capability()
    return {
        "dtype": "bfloat16" if major >= 8 else "float16",  # a T4 has no fast bfloat16
        "enable_lora": True,
        "max_lora_rank": 16,
        "max_model_len": 1024,
        "gpu_memory_utilization": 0.85,
        "seed": 42,
    }


def stage_vllm_offline(out: Path) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    from maintriage.llm import TrainConfig

    splits, faults, gold = _test_set()
    model_id = TrainConfig().model_id
    adapter = str(out / "adapter")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    prompts = _prompts(tokenizer, faults, splits.labels)
    llm = LLM(model=model_id, **_vllm_engine_kwargs())
    params = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)
    lora = LoRARequest("triage", 1, adapter)
    llm.generate(prompts[:16], params, lora_request=lora)  # warm-up
    started = time.perf_counter()
    outputs = llm.generate(prompts, params, lora_request=lora)
    seconds = time.perf_counter() - started
    parsed = [parse_answer(o.outputs[0].text, splits.labels) for o in outputs]
    generated = sum(len(o.outputs[0].token_ids) for o in outputs)
    _write(
        out,
        "vllm_offline",
        {
            "engine": "vLLM offline batch, 16-bit base + LoRA adapter",
            "gpu": _gpu_name(),
            "reports": len(faults),
            "seconds": round(seconds, 2),
            "reports_per_second": round(len(faults) / seconds, 1),
            "output_tokens_per_second": round(generated / seconds, 1),
            "scores": score(gold, parsed),
        },
    )


def stage_vllm_server(out: Path, port: int = 8000) -> None:
    """Start `vllm serve` with the adapter and send the test set at several concurrency levels."""
    import asyncio
    import subprocess
    import sys

    import httpx
    from transformers import AutoTokenizer

    from maintriage.llm import TrainConfig

    splits, faults, gold = _test_set()
    model_id = TrainConfig().model_id
    kwargs = _vllm_engine_kwargs()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    prompts = _prompts(tokenizer, faults, splits.labels)
    command = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_id, "--port", str(port), "--dtype", kwargs["dtype"],
        "--enable-lora", "--max-lora-rank", "16", "--lora-modules", f"triage={out / 'adapter'}",
        "--max-model-len", "1024", "--gpu-memory-utilization", "0.85", "--seed", "42",
    ]  # fmt: skip
    log = open(out / "vllm_server.log", "w")
    server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://localhost:{port}"
    try:
        for _ in range(600):
            try:
                if httpx.get(f"{base}/health", timeout=2).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if server.poll() is not None:
                raise RuntimeError(f"vLLM server exited; see {out / 'vllm_server.log'}")
            time.sleep(1)
        else:
            raise RuntimeError("vLLM server did not become healthy in 10 minutes")

        async def run_level(concurrency: int) -> dict:
            gate = asyncio.Semaphore(concurrency)
            latencies: list[float] = [0.0] * len(prompts)
            answers: list[str] = [""] * len(prompts)

            async with httpx.AsyncClient(base_url=base, timeout=120) as client:

                async def one(i: int) -> None:
                    async with gate:
                        started = time.perf_counter()
                        response = await client.post(
                            "/v1/completions",
                            json={
                                "model": "triage",
                                "prompt": prompts[i],
                                "max_tokens": MAX_NEW_TOKENS,
                                "temperature": 0.0,
                            },
                        )
                        response.raise_for_status()
                        latencies[i] = time.perf_counter() - started
                        answers[i] = response.json()["choices"][0]["text"]

                await asyncio.gather(*(one(i) for i in range(min(16, len(prompts)))))  # warm-up
                started = time.perf_counter()
                await asyncio.gather(*(one(i) for i in range(len(prompts))))
                seconds = time.perf_counter() - started
            parsed = [parse_answer(a, splits.labels) for a in answers]
            return {
                "concurrency": concurrency,
                "seconds": round(seconds, 2),
                "requests_per_second": round(len(prompts) / seconds, 1),
                **summarize_latencies(latencies),
                "accuracy": score(gold, parsed)["accuracy"],
            }

        levels = [asyncio.run(run_level(c)) for c in CONCURRENCY]
    finally:
        server.terminate()
        server.wait(timeout=60)
        log.close()
    _write(
        out,
        "vllm_server",
        {
            "engine": "vLLM OpenAI-compatible server, LoRA adapter served by name",
            "gpu": _gpu_name(),
            "reports": len(prompts),
            "levels": levels,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("stage", choices=["train", "hf", "vllm-offline", "vllm-server"])
    parser.add_argument("--out", type=Path, default=Path("results/serving"))
    args = parser.parse_args()
    {
        "train": stage_train,
        "hf": stage_hf,
        "vllm-offline": stage_vllm_offline,
        "vllm-server": stage_vllm_server,
    }[args.stage](args.out)


if __name__ == "__main__":
    main()
