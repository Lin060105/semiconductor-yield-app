"""Independent recomputation of the research v3 formal results.

Read-only audit script. It does not import anything from ``experiments/`` and
uses only the standard library, NumPy, and SciPy, so that an arithmetic or
bookkeeping error in the project code would show up as a mismatch here.

Usage (from any directory):
    python -B independent_recompute_v3.py <project_root>

``<project_root>`` must contain ``data/`` and ``results/research_v3/``.
Nothing is written; all output goes to stdout.
"""

import csv
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

TOL = 1e-9
problems = []


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def check(label, mine, theirs, tol=TOL):
    ok = (
        (isinstance(mine, float) and isinstance(theirs, float) and math.isnan(mine) and math.isnan(theirs))
        or abs(float(mine) - float(theirs)) <= tol * max(1.0, abs(float(theirs)))
    )
    if not ok:
        problems.append(f"{label}: recomputed {mine!r} vs recorded {theirs!r}")
    return ok


def average_precision(y, s):
    """Step-wise AP: sum over distinct thresholds of (R_k - R_{k-1}) * P_k."""
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    total = y.sum()
    if total == 0:
        return float("nan")
    ap, tp, prev_recall = 0.0, 0, 0.0
    i, n = 0, len(y)
    while i < n:
        j = i
        while j < n and s[j] == s[i]:
            tp += y[j]
            j += 1
        recall, precision = tp / total, tp / j
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
    return float(ap)


def roc_auc(y, s):
    """Mann-Whitney form with average ranks for ties."""
    pos, neg = int(y.sum()), int(len(y) - y.sum())
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = stats.rankdata(s)
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def brier(y, p):
    return float(np.mean((y - p) ** 2))


def log_loss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def holm(pvals):
    order = np.argsort(pvals, kind="mergesort")
    out, running, m = np.empty(len(pvals)), 0.0, len(pvals)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[idx]))
        out[idx] = running
    return out


def circular_block_bootstrap(diff, n_iter, block, seed):
    """Own implementation; draws block starts in the same order as the project code."""
    n = len(diff)
    rng = np.random.default_rng(seed)
    blocks_needed = math.ceil(n / block)
    starts = rng.integers(0, n, size=(n_iter, blocks_needed))
    effect = float(diff.mean())
    centred = diff - effect
    boot, null = np.empty(n_iter), np.empty(n_iter)
    offsets = np.arange(block)
    for b in range(n_iter):
        idx = ((starts[b][:, None] + offsets[None, :]) % n).ravel()[:n]
        boot[b] = diff[idx].mean()
        null[b] = centred[idx].mean()
    p = (1 + np.count_nonzero(np.abs(null) >= abs(effect))) / (n_iter + 1)
    hi, lo = np.quantile(boot, 0.975), np.quantile(boot, 0.025)
    return effect, 2 * effect - hi, 2 * effect - lo, float(p)


def main(root):
    root = Path(root)
    v3 = root / "results" / "research_v3"

    # ---- raw labels, read independently -------------------------------------
    raw_y, raw_t = [], []
    with open(root / "data" / "secom_labels.txt", encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if not parts:
                continue
            raw_y.append(1 if int(parts[0]) == 1 else 0)
            stamp = " ".join(parts[1:]).strip('"')
            raw_t.append(datetime.strptime(stamp, "%d/%m/%Y %H:%M:%S"))
    raw_y = np.array(raw_y)
    print(f"[raw] rows={len(raw_y)} fails={int(raw_y.sum())} first={raw_t[0]} last={raw_t[-1]}")
    order = sorted(range(len(raw_t)), key=lambda i: (raw_t[i], i))  # stable chronological order
    position = {row: pos for pos, row in enumerate(order)}

    # ==== TEMPORAL ============================================================
    T = v3 / "temporal_formal"
    pred = read_csv(T / "temporal_test_predictions.csv")
    met = {int(r["window_id"]): r for r in read_csv(T / "temporal_test_metrics.csv")}
    summ = read_csv(T / "window_summary.csv")
    print(f"\n[temporal] prediction rows={len(pred)}")

    ids = [int(r["source_row_id"]) for r in pred]
    if len(set(ids)) != len(ids):
        problems.append("temporal: duplicated source_row_id in test predictions")
    for r in pred:
        i = int(r["source_row_id"])
        if int(r["y_true"]) != raw_y[i]:
            problems.append(f"temporal: y_true mismatch with raw label at row {i}")
        if datetime.fromisoformat(r["timestamp"]) != raw_t[i]:
            problems.append(f"temporal: timestamp mismatch with raw file at row {i}")
        if int(r["y_pred"]) != int(float(r["fail_score"]) >= float(r["selected_threshold"])):
            problems.append(f"temporal: y_pred inconsistent with threshold at row {i}")

    pooled = dict(tp=0, fp=0, fn=0, n=0)
    for w in sorted(met):
        rows = [r for r in pred if int(r["window_id"]) == w]
        y = np.array([int(r["y_true"]) for r in rows])
        s = np.array([float(r["fail_score"]) for r in rows])
        yp = np.array([int(r["y_pred"]) for r in rows])
        base = np.array([float(r["prevalence_baseline_probability"]) for r in rows])
        tp, fp, fn = int(((y == 1) & (yp == 1)).sum()), int(((y == 0) & (yp == 1)).sum()), int(((y == 1) & (yp == 0)).sum())
        n = len(y)
        cost = (100 * fn + 2 * (tp + fp) + 5 * fp) * 1000 / n
        m = met[w]
        for key, mine in [
            ("tp", tp), ("fp", fp), ("fn", fn), ("test_rows", n), ("test_fails", int(y.sum())),
            ("cost_per_1000_wafers", cost),
            ("prevalence_baseline_cost_per_1000_wafers", 100 * y.sum() * 1000 / n),
            ("review_rate", (tp + fp) / n),
            ("average_precision", average_precision(y, s)),
            ("roc_auc", roc_auc(y, s)),
            ("brier_score", brier(y, s)),
            ("prevalence_baseline_brier_score", brier(y, base)),
            ("log_loss", log_loss(y, s)),
            ("prevalence_baseline_log_loss", log_loss(y, base)),
        ]:
            check(f"temporal window {w} {key}", mine, float(m[key]))

        # leakage-relevant bookkeeping, reconstructed from the raw file only
        pos = sorted(position[int(r["source_row_id"])] for r in rows)
        contiguous = pos == list(range(pos[0], pos[-1] + 1))
        train_n = pos[0] - 200  # validation segment is the 200 rows before the test segment
        train_rows = order[:train_n]
        val_rows = order[train_n:pos[0]]
        train_prev = raw_y[train_rows].mean()
        check(f"temporal window {w} training prevalence", float(train_prev), float(base[0]))
        t_train_max = max(raw_t[i] for i in train_rows)
        t_val_min, t_val_max = min(raw_t[i] for i in val_rows), max(raw_t[i] for i in val_rows)
        t_test_min = min(raw_t[int(r["source_row_id"])] for r in rows)
        ordered = t_train_max < t_val_min and t_val_max < t_test_min
        if not (contiguous and ordered):
            problems.append(f"temporal window {w}: segments not contiguous/ordered")
        rec = {r["segment"]: r for r in summ if int(r["window_id"]) == w}
        check(f"temporal window {w} train rows", train_n, int(rec["train"]["rows"]))
        check(f"temporal window {w} train fails", int(raw_y[train_rows].sum()), int(rec["train"]["fails"]))
        check(f"temporal window {w} validation fails", int(raw_y[val_rows].sum()), int(rec["validation"]["fails"]))
        print(
            f"  window {w}: n={n} fails={int(y.sum())} TP/FP/FN={tp}/{fp}/{fn} cost/1000={cost:.1f} "
            f"AP={average_precision(y, s):.4f} AUC={roc_auc(y, s):.4f} Brier={brier(y, s):.4f} | "
            f"train={train_n} val_fails={int(raw_y[val_rows].sum())} test_pos={pos[0]}..{pos[-1]} ordered={ordered}"
        )
        for k, v in (("tp", tp), ("fp", fp), ("fn", fn), ("n", n)):
            pooled[k] += v

    pc = (100 * pooled["fn"] + 2 * (pooled["tp"] + pooled["fp"]) + 5 * pooled["fp"]) * 1000 / pooled["n"]
    pb = 100 * (pooled["tp"] + pooled["fn"]) * 1000 / pooled["n"]
    print(f"  pooled: {pooled} cost/1000={pc:.3f} no-review={pb:.3f} diff={pc - pb:.3f}")

    # inference, rows in chronological order
    rows = sorted(pred, key=lambda r: (r["timestamp"], int(r["window_id"])))
    y = np.array([int(r["y_true"]) for r in rows], dtype=float)
    yp = np.array([int(r["y_pred"]) for r in rows], dtype=float)
    s = np.clip(np.array([float(r["fail_score"]) for r in rows]), 1e-15, 1 - 1e-15)
    b = np.clip(np.array([float(r["prevalence_baseline_probability"]) for r in rows]), 1e-15, 1 - 1e-15)
    d_cost = 1000 * (100 * (y * (1 - yp)) + 2 * yp + 5 * ((1 - y) * yp) - 100 * y)
    d_brier = (y - s) ** 2 - (y - b) ** 2
    d_ll = -(y * np.log(s) + (1 - y) * np.log(1 - s)) + (y * np.log(b) + (1 - y) * np.log(1 - b))
    inf = {r["metric"]: r for r in read_csv(T / "statistical_inference.csv")}
    raw_p = {}
    print("  inference (same seeds as config: 123 + endpoint index, block 25, 2000 iterations)")
    for k, (name, d) in enumerate([("cost_per_1000_wafers", d_cost), ("brier_score", d_brier), ("log_loss", d_ll)]):
        eff, lo, hi, p = circular_block_bootstrap(d, 2000, 25, 123 + k)
        raw_p[name] = p
        rec = inf[name]
        check(f"temporal {name} effect", eff, float(rec["effect_estimate"]))
        check(f"temporal {name} ci_lower", lo, float(rec["ci_lower"]), 1e-7)
        check(f"temporal {name} ci_upper", hi, float(rec["ci_upper"]), 1e-7)
        check(f"temporal {name} p", p, float(rec["raw_p_value"]), 1e-7)
        print(f"    {name}: effect={eff:.6f} CI=[{lo:.6f}, {hi:.6f}] p={p:.6f}")
    adj = holm(np.array([raw_p["brier_score"], raw_p["log_loss"]]))
    check("temporal holm brier", adj[0], float(inf["brier_score"]["adjusted_p_value"]), 1e-7)
    check("temporal holm log_loss", adj[1], float(inf["log_loss"]["adjusted_p_value"]), 1e-7)

    print("  robustness of the primary interval to the random seed (not in the formal outputs)")
    for seed in (1, 2, 3, 4, 5):
        eff, lo, hi, p = circular_block_bootstrap(d_cost, 2000, 25, seed)
        print(f"    seed {seed}: CI=[{lo:.1f}, {hi:.1f}] p={p:.3f}")

    # ==== NESTED ==============================================================
    F = v3 / "formal"
    npred = read_csv(F / "outer_test_predictions.csv")
    nmet = read_csv(F / "outer_test_metrics.csv")
    print(f"\n[nested] prediction rows={len(npred)}")
    per_fold = {}
    for role in ("selected_procedure", "primary_baseline"):
        rr = [r for r in npred if r["evaluation_role"] == role]
        seen = [int(r["row_id"]) for r in rr]
        if sorted(seen) != list(range(len(raw_y))):
            problems.append(f"nested {role}: rows are not each evaluated exactly once")
        for r in rr:
            if int(r["y_true"]) != raw_y[int(r["row_id"])]:
                problems.append(f"nested {role}: y_true mismatch at row {r['row_id']}")
            if int(r["y_pred"]) != int(float(r["fail_score"]) >= float(r["selected_threshold"])):
                problems.append(f"nested {role}: y_pred inconsistent at row {r['row_id']}")
        for fold in range(5):
            fr = [r for r in rr if int(r["outer_fold"]) == fold]
            y = np.array([int(r["y_true"]) for r in fr])
            s = np.array([float(r["fail_score"]) for r in fr])
            yp = np.array([int(r["y_pred"]) for r in fr])
            tp, fp, fn = int(((y == 1) & (yp == 1)).sum()), int(((y == 0) & (yp == 1)).sum()), int(((y == 1) & (yp == 0)).sum())
            m = next(r for r in nmet if r["evaluation_role"] == role and int(r["outer_fold"]) == fold)
            train_prev = (raw_y.sum() - y.sum()) / (len(raw_y) - len(y))
            base = np.full(len(y), train_prev)
            bs, bb = brier(y, s), brier(y, base)
            vals = {
                "cost_per_sample": (100 * fn + 5 * fp) / len(y),
                "recall": tp / (tp + fn),
                "average_precision": average_precision(y, s),
                "roc_auc": roc_auc(y, s),
                "brier_score": bs,
                "brier_skill_score": 1 - bs / bb,
                "log_loss": log_loss(y, s),
            }
            for key, mine in vals.items():
                check(f"nested {role} fold {fold} {key}", mine, float(m[key]))
            for key, mine in (("tp", tp), ("fp", fp), ("fn", fn), ("outer_test_rows", len(y)), ("outer_train_rows", len(raw_y) - len(y))):
                check(f"nested {role} fold {fold} {key}", mine, int(m[key]))
            per_fold[(role, fold)] = dict(vals, n_test=len(y), n_train=len(raw_y) - len(y), flagged=(tp + fp) / len(y))
        print(f"  {role}: flagged fraction by fold = {[round(per_fold[(role, f)]['flagged'], 3) for f in range(5)]}")

    ninf = {r["metric"]: r for r in read_csv(F / "statistical_inference.csv")}
    raw = {}
    for name in ("cost_per_sample", "average_precision", "recall", "brier_skill_score", "log_loss"):
        d = np.array([per_fold[("selected_procedure", f)][name] - per_fold[("primary_baseline", f)][name] for f in range(5)])
        ratio = np.mean([per_fold[("selected_procedure", f)]["n_test"] / per_fold[("selected_procedure", f)]["n_train"] for f in range(5)])
        corr = 1 / 5 + ratio
        se = math.sqrt(corr) * d.std(ddof=1)
        tcrit = stats.t.ppf(0.975, 4)
        eff = d.mean()
        p = 2 * stats.t.sf(abs(eff / se), 4)
        raw[name] = p
        rec = ninf[name]
        check(f"nested {name} effect", eff, float(rec["effect_estimate"]))
        check(f"nested {name} ci_lower", eff - tcrit * se, float(rec["ci_lower"]), 1e-7)
        check(f"nested {name} ci_upper", eff + tcrit * se, float(rec["ci_upper"]), 1e-7)
        check(f"nested {name} p", p, float(rec["raw_p_value"]), 1e-7)
        naive_se = d.std(ddof=1) / math.sqrt(5)
        print(
            f"  {name}: effect={eff:.6f} CI=[{eff - tcrit * se:.6f}, {eff + tcrit * se:.6f}] p={p:.6f} "
            f"(uncorrected paired t would give p={2 * stats.t.sf(abs(eff / naive_se), 4):.4f})"
        )
    sec = ["average_precision", "recall", "brier_skill_score", "log_loss"]
    for name, a in zip(sec, holm(np.array([raw[k] for k in sec]))):
        check(f"nested holm {name}", a, float(ninf[name]["adjusted_p_value"]), 1e-7)

    print(f"\nMISMATCHES: {len(problems)}")
    for item in problems:
        print("  -", item)


if __name__ == "__main__":
    main(sys.argv[1])
