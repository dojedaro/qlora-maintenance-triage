from maintriage.serve import summarize_latencies


def test_summarize_latencies_reports_milliseconds():
    result = summarize_latencies([0.1, 0.2, 0.3, 0.4, 1.0])
    assert result == {"p50_ms": 300.0, "p95_ms": 1000.0, "mean_ms": 400.0}


def test_summarize_latencies_single_value():
    assert summarize_latencies([0.05])["p95_ms"] == 50.0
