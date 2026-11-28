import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

README_START = "<!-- RESULTS:START -->"
README_END = "<!-- RESULTS:END -->"

CSV_COLUMNS = ["variant", "technique", "mode", "accuracy", "acc_drop_pts", "raw_bytes",
               "gzip_bytes", "size_ratio", "latency_ms_median", "latency_ms_p95",
               "speedup", "gate_passed", "passed_on", "gate_reasons", "run_id"]


def pareto_front(rows, x_key, y_key="accuracy"):
    ordered = sorted(rows, key=lambda r: (r[x_key], -r[y_key]))
    front, best = [], float("-inf")
    for r in ordered:
        if r[y_key] > best:
            front.append(r)
            best = r[y_key]
    return front


def _gate_label(row):
    if row.get("is_reference"):
        return "reference"
    return "PASS" if row["gate_passed"] else "FAIL"


def plot_pareto(rows, reference, champion, rules, out_path):
    panels = [("gzip_bytes", "Gzipped model size (KB)", 1 / 1024),
              ("latency_ms_median", "Median latency, 1 thread (ms)", 1.0)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    threshold = (reference["accuracy"] * 100) - rules["max_acc_drop_pts"]

    for ax, (key, xlabel, scale) in zip(axes, panels):
        front = pareto_front(rows, key)
        ax.plot([r[key] * scale for r in front], [r["accuracy"] * 100 for r in front],
                "--", color="tab:blue", alpha=0.6)
        for r in rows:
            label = _gate_label(r)
            style = {"reference": ("s", "black"), "PASS": ("o", "tab:green"),
                     "FAIL": ("o", "tab:red")}[label]
            ax.scatter(r[key] * scale, r["accuracy"] * 100, marker=style[0],
                       color=style[1], s=60, zorder=3)
            ax.annotate(r["variant"], (r[key] * scale, r["accuracy"] * 100),
                        textcoords="offset points", xytext=(5, 5), fontsize=8)
        if champion is not None:
            ax.scatter(champion[key] * scale, champion["accuracy"] * 100, marker="*",
                       s=350, color="gold", edgecolor="black", zorder=4)
        ax.axhline(threshold, color="gray", linestyle=":")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test accuracy (%)")
        ax.grid(alpha=0.3)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="s", color="black", linestyle="", label="float32 reference"),
               Line2D([], [], marker="o", color="tab:green", linestyle="", label="passes gate"),
               Line2D([], [], marker="o", color="tab:red", linestyle="", label="fails gate"),
               Line2D([], [], marker="*", color="gold", markeredgecolor="black", markersize=14,
                      linestyle="", label="champion"),
               Line2D([], [], color="tab:blue", linestyle="--", label="Pareto front"),
               Line2D([], [], color="gray", linestyle=":",
                      label=f"accuracy floor ({rules['max_acc_drop_pts']:.1f} pt below reference)")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=9, frameon=False)
    axes[0].set_title("Accuracy vs gzipped size")
    axes[1].set_title("Accuracy vs latency")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def markdown_table(rows):
    header = ("| Variant | Technique | Test acc (%) | Acc drop (pts) | Gzip size (KB) | "
              "Size ratio | Median latency (ms) | Speedup | Gate |")
    lines = [header, "|" + "---|" * 9]
    for r in rows:
        lines.append(
            f"| {r['variant']} | {r['technique']} | {r['accuracy'] * 100:.2f} | "
            f"{r['acc_drop_pts']:.2f} | {r['gzip_bytes'] / 1024:.1f} | "
            f"{r['size_ratio']:.2f}x | {r['latency_ms_median']:.3f} | "
            f"{r['speedup']:.2f}x | {_gate_label(r)} |")
    return "\n".join(lines)


def observations(rows, reference, champion):
    candidates = [r for r in rows if not r.get("is_reference")]
    passed = [r for r in candidates if r["gate_passed"]]
    smallest = min(candidates, key=lambda r: r["gzip_bytes"])
    fastest = min(candidates, key=lambda r: r["latency_ms_median"])
    most_accurate = max(candidates, key=lambda r: r["accuracy"])
    lines = [
        f"- {len(passed)} of {len(candidates)} compressed variants passed the gate.",
        f"- Reference float32 TFLite: {reference['accuracy'] * 100:.2f}% accuracy, "
        f"{reference['gzip_bytes'] / 1024:.1f} KB gzipped, "
        f"{reference['latency_ms_median']:.3f} ms median latency.",
        f"- Smallest variant: {smallest['variant']} at {smallest['gzip_bytes'] / 1024:.1f} KB "
        f"({smallest['size_ratio']:.2f}x smaller, {smallest['acc_drop_pts']:.2f} pt drop).",
        f"- Fastest variant: {fastest['variant']} at {fastest['latency_ms_median']:.3f} ms "
        f"({fastest['speedup']:.2f}x vs reference).",
        f"- Most accurate compressed variant: {most_accurate['variant']} "
        f"({most_accurate['accuracy'] * 100:.2f}%).",
    ]
    failed = [r for r in candidates if not r["gate_passed"]]
    for r in failed:
        lines.append(f"- {r['variant']} failed: {r['gate_reasons']}.")
    if champion is None:
        lines.append("- No variant passed, so nothing was registered.")
    return "\n".join(lines)


def results_block(rows, reference, champion, rules, registry_info, image_rel_path):
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    if champion is None:
        champ = "**Champion:** none (no variant passed the gate)."
    else:
        champ = (f"**Champion:** `{champion['variant']}` - "
                 f"{champion['accuracy'] * 100:.2f}% accuracy "
                 f"({champion['acc_drop_pts']:.2f} pt drop), "
                 f"{champion['size_ratio']:.2f}x smaller, {champion['speedup']:.2f}x speedup, "
                 f"passed on: {champion['passed_on']}.")
        if registry_info:
            champ += (f" Registered as `{registry_info['name']}` version "
                      f"{registry_info['version']} with alias `@{registry_info['alias']}`.")
    return "\n".join([
        f"_Generated by `run_pipeline.py` on {stamp}. Ratios and speedups are relative to "
        f"the float32 TFLite reference._",
        "",
        markdown_table(rows),
        "",
        champ,
        "",
        f"Gate: accuracy drop < {rules['max_acc_drop_pts']:.1f} pt AND "
        f"(gzipped size >= {rules['min_size_ratio']:.1f}x smaller OR "
        f"median latency >= {rules['min_speedup']:.1f}x faster).",
        "",
        f"![Pareto plot]({image_rel_path})",
        "",
        "**Computed observations**",
        "",
        observations(rows, reference, champion),
    ])


def update_readme(readme_path, block):
    text = Path(readme_path).read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        print(f"[report] markers not found in {readme_path}, README left unchanged")
        return False
    head, rest = text.split(README_START, 1)
    _, tail = rest.split(README_END, 1)
    new_text = f"{head}{README_START}\n{block}\n{README_END}{tail}"
    Path(readme_path).write_text(new_text, encoding="utf-8")
    return True


def write_reports(rows, reference, champion, rules, results_dir, registry_info=None,
                  readme_path=None, image_rel_path="results/pareto.png"):
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    plot_path = plot_pareto(rows, reference, champion, rules, results_dir / "pareto.png")

    block = results_block(rows, reference, champion, rules, registry_info, image_rel_path)
    md_path = results_dir / "summary.md"
    md_path.write_text(block.replace(image_rel_path, "pareto.png") + "\n", encoding="utf-8")

    gate_path = results_dir / "gate_report.json"
    gate_path.write_text(json.dumps({
        "rules": rules,
        "reference": reference["variant"],
        "champion": champion["variant"] if champion else None,
        "registry": registry_info,
        "variants": [{k: r.get(k) for k in CSV_COLUMNS} for r in rows],
    }, indent=2), encoding="utf-8")

    if readme_path:
        update_readme(readme_path, block)
    return [csv_path, plot_path, md_path, gate_path]
