import json

import pytest

import router


def labelled(qid, split, label, query, correct, usd=0.001, rewrite_usd=0.0, all_failed=False, type_="single",
             group=None, input_tokens=100, output_tokens=20, rewrite_input_tokens=0, rewrite_output_tokens=0,
             local_ms_base=10.0, llm_s=1.0, rewrite_s=0.0, cold_start=False):
    row = {"id": qid, "type": type_, "split": split, "group": group or qid, "query": query,
           "rewrite_usd": rewrite_usd, "rewrite_input_tokens": rewrite_input_tokens,
           "rewrite_output_tokens": rewrite_output_tokens, "rewrite_s": rewrite_s,
           "label": label, "all_failed": all_failed,
           "routes": {r: {"text": "", "correct": correct[r], "usd": usd * (i + 1),
                          "input_tokens": input_tokens * (i + 1), "output_tokens": output_tokens,
                          "local_ms": local_ms_base * i, "llm_s": llm_s, "chunks": []}
                      for i, r in enumerate(router.ROUTES)}}
    if cold_start:
        row["cold_start"] = True
    return row


def test_router_learns_and_falls_back_to_deep_when_unsure():
    texts = ["what is the capital of france"] * 5 + ["how many vacation days do employees get"] * 5 + \
            ["compare the edge server cost and the robot limit"] * 5
    labels = ["none"] * 5 + ["light"] * 5 + ["deep"] * 5
    confident = router.Router(threshold=0.0).fit(texts, labels)
    assert confident.route(["what is the capital of spain", "how many sick days do employees get"]) == ["none", "light"]
    unsure = router.Router(threshold=0.99).fit(texts, labels)
    assert unsure.route(["what is the capital of spain"]) == ["deep"]


def test_score_charges_rewrites_only_where_they_are_used(monkeypatch):
    monkeypatch.setenv("GENERATOR_INPUT_USD_PER_MILLION", "1.0")
    monkeypatch.setenv("GENERATOR_OUTPUT_USD_PER_MILLION", "2.0")
    rows = [labelled("a", "test", "none", "q", {"none": True, "light": True, "deep": True},
                     input_tokens=100, output_tokens=50, rewrite_input_tokens=500, rewrite_output_tokens=100, rewrite_s=0.5),
            labelled("b", "test", "deep", "q", {"none": False, "light": False, "deep": True},
                     input_tokens=100, output_tokens=50, rewrite_input_tokens=500, rewrite_output_tokens=100, rewrite_s=0.5)]
    never = router.score(rows, ["none", "none"], charge_rewrite=False)
    routed = router.score(rows, ["none", "deep"], charge_rewrite=True)
    assert never["accuracy"] == 0.5 and routed["accuracy"] == 1.0
    assert never["tokens_per_1k"] == pytest.approx(150_000.0)
    assert routed["tokens_per_1k"] == pytest.approx(850_000.0)  # (150+600 + 350+600) / 2 * 1000
    assert never["gpu_s_per_1k"] == pytest.approx(1000.0)
    assert routed["gpu_s_per_1k"] == pytest.approx(1500.0)
    assert "usd_per_1k" in never and "usd_per_1k" in routed


def test_score_omits_dollars_without_price_env_vars(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.delenv("GENERATOR_INPUT_USD_PER_MILLION", raising=False)
    monkeypatch.delenv("GENERATOR_OUTPUT_USD_PER_MILLION", raising=False)
    rows = [labelled("a", "test", "none", "q", {"none": True, "light": True, "deep": True}),
            labelled("b", "test", "light", "q", {"none": False, "light": True, "deep": True})]
    res = router.score(rows, ["none", "light"], charge_rewrite=True)
    assert "usd_per_1k" not in res
    assert res["tokens_per_1k"] > 0 and res["gpu_s_per_1k"] == pytest.approx(1000.0)
    assert router.cost_definition()["primary"] == "tokens_per_1k_and_gpu_s_per_1k"


def test_score_latency_e2e_and_drops_cold_start_from_local_ms():
    rows = [
        labelled("a", "test", "light", "q", {"none": True, "light": True, "deep": True},
                 local_ms_base=5000.0, llm_s=1.0, rewrite_s=0.2, cold_start=True),
        labelled("b", "test", "light", "q", {"none": True, "light": True, "deep": True},
                 local_ms_base=10.0, llm_s=1.0, rewrite_s=0.2),
        labelled("c", "test", "light", "q", {"none": True, "light": True, "deep": True},
                 local_ms_base=20.0, llm_s=2.0, rewrite_s=0.2),
    ]
    res = router.score(rows, ["light", "light", "light"], charge_rewrite=True)
    assert res["local_ms_p50"] == pytest.approx(15.0)
    assert res["local_ms_p95"] <= 20.0
    assert res["e2e_s_p50"] == pytest.approx(2.22, abs=1e-2)
    assert res["e2e_s_p95"] >= res["e2e_s_p50"]


def test_group_bootstrap_moves_whole_groups():
    rows = [{"group": g} for g in "aabbcc"]
    mean, ci = router.group_bootstrap(rows, [1, 0, 1, 0, 1, 0])
    assert mean == 0.5 and ci == [0.5, 0.5]  # every group is 1/2, so resampling groups can't move the mean


def test_evaluate_reports_baselines_oracle_and_router_accuracy(tmp_path, monkeypatch):
    rows = []
    for i in range(12):
        split = "train" if i < 9 else "test"
        rows.append(labelled(f"g{i}", split, "none", f"what is the capital of country {i}",
                             {"none": True, "light": False, "deep": False}, type_="general"))
        rows.append(labelled(f"c{i}", split, "light", f"how many vacation days policy {i}",
                             {"none": False, "light": True, "deep": True}))
        rows.append(labelled(f"x{i}", split, "deep", f"which documents took effect on date {i}",
                             {"none": False, "light": False, "deep": False}, all_failed=True))
    monkeypatch.setattr(router, "RESULTS", tmp_path)
    monkeypatch.setattr(router, "questions", lambda: [{"id": r["id"]} for r in rows])
    (tmp_path / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = router.evaluate(threshold=0.0)
    systems = report["systems"]
    assert systems["oracle"]["accuracy"] == systems["router"]["accuracy"] == pytest.approx(2 / 3, abs=1e-3)
    assert systems["never retrieve"]["accuracy"] == pytest.approx(1 / 3, abs=1e-3)
    assert systems["oracle"]["routes"] == {"none": 3, "light": 3, "deep": 3}  # route order; all-failed -> deep
    assert report["deep_breakdown_train"] == {"genuine_deep": 0, "all_failed": 9}
    assert report["router_accuracy"]["all_failed_left_out"] == 3 and report["router_accuracy"]["overall"] == 1.0
    assert report["router_accuracy"]["overall_ci95"] == [1.0, 1.0]
    assert report["router_accuracy"]["majority_class"] in ("none", "light")
    assert report["router_accuracy"]["majority_baseline"] == pytest.approx(0.5)
    assert report["company_questions_only"]["systems"]["always light"]["n"] == 6
    assert "meta" in report and "cost_definition" in report
    assert (tmp_path / "routing.json").exists() and (tmp_path / "misroutes.csv").exists()


def test_evaluate_refuses_labels_with_missing_questions(tmp_path, monkeypatch):
    rows = [labelled("a", "train", "none", "q", {"none": True, "light": True, "deep": True}),
            labelled("b", "test", "none", "q", {"none": True, "light": True, "deep": True})]
    monkeypatch.setattr(router, "RESULTS", tmp_path)
    monkeypatch.setattr(router, "questions", lambda: [{"id": "a"}, {"id": "b"}, {"id": "c"}])
    (tmp_path / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="1 questions have no row"):
        router.evaluate(threshold=0.0)


def test_spotcheck_never_overwrites_hand_marks(tmp_path, monkeypatch):
    monkeypatch.setattr(router, "RESULTS", tmp_path)
    (tmp_path / "spotcheck.csv").write_text("id,label_ok\np3-001,1\n")
    with pytest.raises(SystemExit, match="already has hand marks"):
        router.spotcheck(5, 0)


def test_oracle_uses_route_order_not_measured_cost():
    row = labelled("a", "test", "none", "q", {"none": True, "light": True, "deep": True})
    row["routes"]["none"]["usd"] = 0.02
    row["routes"]["deep"]["usd"] = 0.0001
    result = router.compare([row], ["none"])["systems"]["oracle"]
    assert result["routes"] == {"none": 1}
    for route in router.ROUTES:
        row["routes"][route]["correct"] = False
    row["label"] = "deep"
    row["all_failed"] = True
    assert router.compare([row], ["none"])["systems"]["oracle"]["routes"] == {"deep": 1}


def test_choose_threshold_uses_group_kfold_on_train(tmp_path, monkeypatch):
    rows = []
    for i in range(15):
        split = "train" if i < 10 else "test"
        rows.append(labelled(f"g{i}", split, "none", f"capital of country {i}",
                             {"none": True, "light": False, "deep": False}, type_="general"))
        rows.append(labelled(f"c{i}", split, "light", f"vacation days policy {i}",
                             {"none": False, "light": True, "deep": True}))
        rows.append(labelled(f"d{i}", split, "deep", f"compare edge server and fleet cost {i}",
                             {"none": False, "light": False, "deep": True}, type_="multi"))
    chosen, info = router.choose_threshold([r for r in rows if r["split"] == "train"])
    assert info["method"] == "group_kfold" and info["folds"] == 5
    assert chosen in router.THRESHOLDS and chosen < 1.0
    monkeypatch.setattr(router, "RESULTS", tmp_path)
    monkeypatch.setattr(router, "questions", lambda: [{"id": r["id"]} for r in rows])
    (tmp_path / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    report = router.evaluate(threshold=None)
    assert report["threshold"] == chosen
    assert report["threshold_selection"]["method"] == "group_kfold"
    assert report["deep_breakdown_train"] == {"genuine_deep": 10, "all_failed": 0}


def test_provenance_records_backend_and_gpu_name(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("GENERATOR_MODEL", "gen-model")
    monkeypatch.setenv("JUDGE_MODEL", "judge-model")
    monkeypatch.setenv("GPU_NAME", "NVIDIA L4")
    meta = router.provenance(fake=False)
    assert meta["backend"] == {"type": "openai-compatible", "host": "127.0.0.1:8000"}
    assert meta["gpu_name"] == "NVIDIA L4"
    assert len(meta["corpus_fingerprint"]) == 64
    assert meta["k"] == {"light": 3, "deep_candidates": 30, "deep": 10}


def test_evaluate_rejects_duplicate_question_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(router, "RESULTS", tmp_path)
    row = labelled("a", "train", "none", "q", {"none": True, "light": True, "deep": True})
    (tmp_path / "labels.jsonl").write_text((json.dumps(row)+"\n")*2)
    with pytest.raises(SystemExit, match="duplicate question IDs"):
        router.evaluate(0.5)


def test_smoke_results_dir_isolates_outputs_and_caps_questions(tmp_path, monkeypatch):
    full_dir = tmp_path / "results"
    smoke_dir = full_dir / "smoke"
    full_dir.mkdir()
    (full_dir / "routing.json").write_text('{"sentinel": "full"}\n')
    (full_dir / "spotcheck.csv").write_text("id,label_ok\np3-001,1\n")

    qs = router.questions(6)
    assert len(qs) == 6
    assert any(q["split"] == "train" for q in qs) and any(q["split"] == "test" for q in qs)
    with pytest.raises(ValueError, match="positive"):
        router.questions(0)

    rows = [labelled(q["id"], q["split"], "none" if i % 2 == 0 else "light", q["question"],
                     {"none": i % 2 == 0, "light": True, "deep": True}, type_=q["type"])
            for i, q in enumerate(qs)]
    smoke_dir.mkdir(parents=True)
    (smoke_dir / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    monkeypatch.setattr(router, "RESULTS", full_dir)
    report = router.evaluate(threshold=0.0, limit=6, results_dir=smoke_dir)
    sheet = router.spotcheck(3, 0, results_dir=smoke_dir)
    assert report["test_questions"] == sum(q["split"] == "test" for q in qs)
    assert (smoke_dir / "routing.json").exists() and sheet == smoke_dir / "spotcheck.csv"
    assert json.loads((full_dir / "routing.json").read_text()) == {"sentinel": "full"}
    assert "p3-001,1" in (full_dir / "spotcheck.csv").read_text()


def test_evaluate_reports_the_effort_the_labels_were_made_at(tmp_path, monkeypatch):
    rows = [labelled(f"q{i}", "train" if i < 6 else "test", "none" if i % 2 else "light", f"question {i}",
                     {"none": bool(i % 2), "light": True, "deep": True}) for i in range(9)]
    monkeypatch.setattr(router, "RESULTS", tmp_path)
    monkeypatch.setattr(router, "questions", lambda: [{"id": r["id"]} for r in rows])
    (tmp_path / "labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "env.json").write_text(json.dumps({"meta": {"generator_effort": "medium", "judge_effort": "xhigh"}}))
    report = router.evaluate(threshold=0.0)  # this process runs at the default efforts, low and high
    assert report["meta"]["generator_effort"] == "medium" and report["meta"]["judge_effort"] == "xhigh"
    (tmp_path / "env.json").write_text(json.dumps({"meta": {}}))  # labels made before effort was recorded
    report = router.evaluate(threshold=0.0)
    assert report["meta"]["generator_effort"] is None and report["meta"]["judge_effort"] is None


def test_exact_abstentions_are_graded_by_rule_and_match_every_recorded_verdict(monkeypatch):
    asked = []
    monkeypatch.setattr(router, "judge", lambda *args: asked.append(args) or {"correct": True, "reason": "judged"})
    types = {q["id"]: q for q in router.questions()}
    recorded = [json.loads(line) for line in (router.ROOT / "results" / "labels.jsonl").read_text().splitlines()]
    abstentions = [(types[r["id"]], route) for r in recorded if "error" not in r for route in r["routes"].values()
                   if route["text"].strip() == router.ABSTAIN]
    assert abstentions
    assert all(router.grade(None, q, route)["correct"] == route["correct"] for q, route in abstentions)
    assert not asked
    q = types[recorded[0]["id"]]
    assert router.grade(None, q, {"text": router.ABSTAIN + " But it may be 25 days."})["reason"] == "judged"  # anything more
    assert len(asked) == 1
    assert router.grade(None, {**q, "type": "unanswerable"}, {"text": router.ABSTAIN, "failed": "cut off"})["correct"] is False
