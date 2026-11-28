from src.gate import gate_decision, select_champion
from src.report import README_END, README_START, pareto_front, update_readme, write_reports

RULES = {"max_acc_drop_pts": 1.0, "min_size_ratio": 2.0, "min_speedup": 2.0}


def make_rows():
    raw = [("fp32_reference", 0.80, 1000, 2.0), ("ptq_dynamic_int8", 0.798, 260, 2.4),
           ("ptq_float16", 0.80, 520, 2.0), ("pruned80_dynamic_int8", 0.78, 90, 2.3)]
    rows = [{"variant": v, "technique": v, "mode": "x", "accuracy": a, "raw_bytes": s * 2,
             "gzip_bytes": s, "latency_ms_median": lat, "latency_ms_p95": lat, "run_id": v}
            for v, a, s, lat in raw]
    rows[0]["is_reference"] = True
    for r in rows:
        r.update(gate_decision(r, rows[0], RULES))
    return rows


def test_pareto_front_drops_dominated_points():
    pts = [{"s": 1, "accuracy": 0.5}, {"s": 2, "accuracy": 0.6},
           {"s": 3, "accuracy": 0.55}, {"s": 4, "accuracy": 0.7}]
    assert [p["s"] for p in pareto_front(pts, "s")] == [1, 2, 4]


def test_update_readme_replaces_only_marked_block(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{README_START}\nold\n{README_END}\noutro\n", encoding="utf-8")
    assert update_readme(readme, "NEW TABLE")
    text = readme.read_text(encoding="utf-8")
    assert "NEW TABLE" in text and "old" not in text
    assert text.startswith("intro") and text.rstrip().endswith("outro")


def test_write_reports_creates_all_outputs(tmp_path):
    rows = make_rows()
    champion = select_champion(rows)
    assert champion["variant"] == "ptq_dynamic_int8"
    outputs = write_reports(rows, rows[0], champion, RULES, tmp_path,
                            {"name": "m", "version": "1", "alias": "champion"})
    assert all(p.exists() and p.stat().st_size > 0 for p in outputs)
    summary = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "ptq_dynamic_int8" in summary and "pruned80_dynamic_int8 failed" in summary
