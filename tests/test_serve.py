from maintriage.serve import summarize_latencies


def test_summarize_latencies_reports_milliseconds():
    result = summarize_latencies([0.1, 0.2, 0.3, 0.4, 1.0])
    assert result == {"p50_ms": 300.0, "p95_ms": 1000.0, "mean_ms": 400.0}


def test_summarize_latencies_single_value():
    assert summarize_latencies([0.05])["p95_ms"] == 50.0


def test_sglang_kwargs_on_t4_use_float16_and_triton():
    from maintriage.serve import sglang_engine_kwargs

    kwargs = sglang_engine_kwargs(7)
    assert kwargs["dtype"] == "float16"
    assert kwargs["attention_backend"] == "triton"
    assert kwargs["lora_backend"] == "triton"


def test_sglang_kwargs_on_ampere_keep_defaults():
    from maintriage.serve import sglang_engine_kwargs

    kwargs = sglang_engine_kwargs(8)
    assert kwargs["dtype"] == "bfloat16"
    assert "attention_backend" not in kwargs


def test_sglang_server_args_name_the_adapter_and_skip_unset_values():
    from maintriage.serve import sglang_engine_kwargs, sglang_server_args

    model = "Qwen/Qwen2.5-1.5B-Instruct"
    args = sglang_server_args(model, "/tmp/adapter", 30000, sglang_engine_kwargs(7))
    assert args[:4] == ["--model-path", model, "--port", "30000"]
    assert args[4:6] == ["--lora-paths", "triage=/tmp/adapter"]
    assert "--attention-backend" in args and "--context-length" in args
    assert "--lora-paths" == args[4] and args.count("--lora-paths") == 1
