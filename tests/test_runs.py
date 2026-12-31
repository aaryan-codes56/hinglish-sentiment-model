from mizaaj.runs import best_run, read_runs, record_run


def test_failed_runs_are_kept_but_never_chosen(tmp_path):
    log = tmp_path / "runs.jsonl"
    record_run(log, model="baseline", settings={"C": 1}, status="ok", macro_f1=0.5)
    record_run(log, model="baseline", settings={"C": 2}, status="failed", error="boom")
    record_run(log, model="baseline", settings={"C": 3}, status="ok", macro_f1=0.6)
    record_run(log, model="other", settings={}, status="ok", macro_f1=0.9)
    assert len(read_runs(log)) == 4
    assert best_run(read_runs(log), "baseline")["settings"] == {"C": 3}
