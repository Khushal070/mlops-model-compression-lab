def gate_decision(row, reference, rules):
    acc_drop_pts = (reference["accuracy"] - row["accuracy"]) * 100.0
    size_ratio = reference["gzip_bytes"] / row["gzip_bytes"]
    speedup = reference["latency_ms_median"] / row["latency_ms_median"]

    acc_ok = acc_drop_pts < rules["max_acc_drop_pts"]
    size_ok = size_ratio >= rules["min_size_ratio"]
    speed_ok = speedup >= rules["min_speedup"]

    reasons = []
    if not acc_ok:
        reasons.append(f"accuracy drop {acc_drop_pts:.2f} pts is not below "
                       f"{rules['max_acc_drop_pts']:.2f}")
    if not (size_ok or speed_ok):
        reasons.append(f"size ratio {size_ratio:.2f}x < {rules['min_size_ratio']:.1f}x and "
                       f"speedup {speedup:.2f}x < {rules['min_speedup']:.1f}x")

    return {"acc_drop_pts": acc_drop_pts,
            "size_ratio": size_ratio,
            "speedup": speedup,
            "gate_passed": acc_ok and (size_ok or speed_ok),
            "passed_on": ", ".join(n for n, ok in (("size", size_ok), ("speed", speed_ok)) if ok),
            "gate_reasons": "; ".join(reasons)}


def select_champion(rows):
    candidates = [r for r in rows if r.get("gate_passed") and not r.get("is_reference")]
    if not candidates:
        return None
    return min(candidates, key=lambda r: (r["gzip_bytes"], -r["accuracy"]))
