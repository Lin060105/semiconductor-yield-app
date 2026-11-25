"""Summarize the post hoc exploratory analyses E1-E4 (read-only).

Computes the quantities listed in section 3 of docs/exploratory_analysis_plan.md
for every exploratory directory and applies the pre-written reading rules of
section 4 mechanically. The rules only choose which sentence describes a
result; they are not hypothesis tests. Writes a Markdown report.

Usage (from the repository root):
    python scripts/summarize_exploratory_results.py [--output docs/exploratory_results_summary.md]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
V3 = REPO_ROOT / "results" / "research_v3"
FORMAL = V3 / "temporal_formal"
E1_DIRS = {"fixed_logistic": "exploratory_fixed_logistic", "fixed_rf": "exploratory_fixed_rf"}
E2_MODELS = {"fixed_logistic": "logistic", "fixed_rf": "rf"}
E2_METHODS = ["sigmoid", "platt_unpenalized"]
E3_ROOT = V3 / "exploratory_shuffled_order"
E4_FILE = V3 / "exploratory_block_length" / "block_length_sensitivity.csv"
WINDOW_COLUMNS = [
    "window_id", "selected_threshold", "tp", "fp", "fn", "review_rate",
    "cost_per_1000_wafers", "prevalence_baseline_cost_per_1000_wafers",
    "average_precision", "test_fail_rate", "lift_at_top_20_percent", "brier_skill_score",
]


def load_run(path):
    """Per-window metrics with score summaries, plus pooled figures for one run directory."""
    metrics = pd.read_csv(path / "temporal_test_metrics.csv")
    predictions = pd.read_csv(path / "temporal_test_predictions.csv")
    inference = pd.read_csv(path / "statistical_inference.csv").set_index("metric")
    costs = yaml.safe_load((path / "resolved_config.yaml").read_text(encoding="utf-8"))["selection"]["utility"]
    scores = predictions.groupby("window_id")["fail_score"].agg(["min", "median", "max"])
    windows = metrics[WINDOW_COLUMNS].merge(
        scores.rename(columns=lambda c: f"score_{c}"), left_on="window_id", right_index=True
    )
    windows["score_range"] = windows["score_max"] - windows["score_min"]
    y = predictions["y_true"].to_numpy()
    pred = predictions["y_pred"].to_numpy()
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    n = len(predictions)
    cost = 1000.0 * (costs["escape_cost"] * fn + costs["review_cost"] * (tp + fp) + costs["overkill_cost"] * fp) / n
    no_review = 1000.0 * costs["escape_cost"] * int(y.sum()) / n
    primary = inference.loc["cost_per_1000_wafers"]
    pooled = {
        "rows": n, "tp": tp, "fp": fp, "fn": fn,
        "cost_per_1000": cost, "no_review_per_1000": no_review, "difference": cost - no_review,
        "ci_lower": float(primary["ci_lower"]), "ci_upper": float(primary["ci_upper"]),
        "effect_estimate": float(primary["effect_estimate"]),
    }
    return windows, pooled


def fmt(value, digits=1):
    return f"{value:,.{digits}f}"


def window_table(windows):
    lines = [
        "| 窗 | threshold | TP/FP/FN | review rate | cost/1,000 | no-review/1,000 | AP | 盛行率 | top-20% lift | Brier skill | 分數 min / median / max |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in windows.itertuples():
        lines.append(
            f"| {row.window_id} | {row.selected_threshold:.4f} | {row.tp}/{row.fp}/{row.fn} | {row.review_rate:.3f} "
            f"| {fmt(row.cost_per_1000_wafers)} | {fmt(row.prevalence_baseline_cost_per_1000_wafers)} "
            f"| {row.average_precision:.3f} | {row.test_fail_rate:.3f} | {row.lift_at_top_20_percent:.2f} "
            f"| {row.brier_skill_score:.3f} | {row.score_min:.4f} / {row.score_median:.4f} / {row.score_max:.4f} |"
        )
    return lines


def pooled_line(name, pooled):
    return (
        f"| {name} | {pooled['tp']}/{pooled['fp']}/{pooled['fn']} | {fmt(pooled['cost_per_1000'])} "
        f"| {fmt(pooled['no_review_per_1000'])} | {pooled['difference']:+,.1f} "
        f"| [{pooled['ci_lower']:,.1f}, {pooled['ci_upper']:,.1f}] |"
    )


POOLED_HEADER = [
    "| 執行 | TP/FP/FN（767 列） | cost/1,000 | no-review/1,000 | 差 | 差的 block bootstrap 區間（descriptive） |",
    "| --- | ---: | ---: | ---: | ---: | --- |",
]


def e1_section(formal_windows, formal_pooled):
    lines = ["## E1 固定模型時序測試", ""]
    runs = {}
    for name, folder in E1_DIRS.items():
        path = V3 / folder
        if not (path / "temporal_test_metrics.csv").exists():
            lines.append(f"- `{folder}`：沒有輸出（未執行或失敗）。")
            continue
        runs[name] = load_run(path)
    lines += [""] + POOLED_HEADER + [pooled_line("正式程序 `temporal_formal`（對照）", formal_pooled)]
    lines += [pooled_line(f"`{E1_DIRS[name]}`", pooled) for name, (_, pooled) in runs.items()]
    lines.append("")
    verdicts = {}
    for name, (windows, pooled) in runs.items():
        merged = windows.merge(formal_windows[["window_id", "cost_per_1000_wafers"]], on="window_id", suffixes=("", "_formal"))
        not_worse = int((merged["cost_per_1000_wafers"] <= merged["cost_per_1000_wafers_formal"]).sum())
        cheaper_pooled = pooled["cost_per_1000"] < formal_pooled["cost_per_1000"]
        verdicts[name] = (cheaper_pooled, not_worse)
        lines.append(f"### `{E1_DIRS[name]}` 逐窗")
        lines.append("")
        lines += window_table(windows)
        lines += ["", f"- 合併成本低於正式程序：{'是' if cheaper_pooled else '否'}；逐窗成本不高於正式程序的窗數：{not_worse}/4。", ""]
    if len(verdicts) == 2:
        if any(cheaper and windows_ok >= 3 for cheaper, windows_ok in verdicts.values()):
            sentence = "結果與『選模不穩定是原因之一』一致"
        elif all(not cheaper for cheaper, _ in verdicts.values()):
            sentence = "固定模型沒有比較好；選模不穩定不足以解釋時序結果"
        else:
            sentence = "結果不一致，無法判斷"
        lines.append(f"**事前規則套用結果：** {sentence}。（另見上表各自對 no-review 的差；低於正式程序但仍高於 no-review 不能寫成有效益。）")
    else:
        lines.append("**事前規則套用結果：** 輸出不齊，無法套用。")
    lines.append("")
    return lines, runs


def e2_section(e1_runs):
    lines = ["## E2 校準方式對照（2 模型 × 3 種校準）", ""]
    table = [
        "| 模型 | 校準 | 各窗分數範圍（max−min） | 範圍中位數 | 各窗 Brier skill | 各窗 TP/FP/FN | 合併差 |",
        "| --- | --- | --- | ---: | --- | --- | ---: |",
    ]
    rules = []
    for name, short in E2_MODELS.items():
        runs = {}
        if name in e1_runs:
            runs["none"] = e1_runs[name]
        for method in E2_METHODS:
            path = V3 / f"exploratory_calibration_{short}_{method}"
            if (path / "temporal_test_metrics.csv").exists():
                runs[method] = load_run(path)
        for method, (windows, pooled) in runs.items():
            table.append(
                f"| {name} | {method} | {' / '.join(f'{v:.4f}' for v in windows['score_range'])} "
                f"| {windows['score_range'].median():.4f} | {' / '.join(f'{v:.3f}' for v in windows['brier_skill_score'])} "
                f"| {' ; '.join(f'{r.tp}/{r.fp}/{r.fn}' for r in windows.itertuples())} | {pooled['difference']:+,.1f} |"
            )
        if all(method in runs for method in E2_METHODS):
            sig, platt = runs["sigmoid"][0], runs["platt_unpenalized"][0]
            ratio = platt["score_range"].median() / sig["score_range"].median()
            same = [
                int(a.window_id) for a, b in zip(sig.itertuples(), platt.itertuples())
                if (a.tp, a.fp, a.fn) == (b.tp, b.fp, b.fn)
            ]
            different = sorted(set(sig["window_id"]) - set(same))
            rules.append(
                f"- {name}：分數範圍中位數比（platt_unpenalized ÷ sigmoid）= {ratio:.2f} → "
                + ("正則化明顯壓縮了分數" if ratio >= 2.0 else "未達「明顯壓縮」的 2 倍門檻")
                + "；"
                + ("壓縮沒有改變決策結果（每窗 TP/FP/FN 相同）" if not different else f"TP/FP/FN 不同的窗：{different}")
                + "。"
            )
            brier_diff = (platt["brier_skill_score"] - sig["brier_skill_score"]).to_numpy()
            direction = "一致較高" if (brier_diff > 0).all() else "一致較低" if (brier_diff < 0).all() else "方向不一致"
            rules.append(f"  - Brier skill（platt_unpenalized − sigmoid）逐窗：{', '.join(f'{v:+.3f}' for v in brier_diff)}（{direction}；只作描述）。")
        else:
            rules.append(f"- {name}：輸出不齊，無法套用。")
    lines += table + ["", "**事前規則套用結果：**", ""] + rules + [""]
    return lines


def e3_section(formal_pooled):
    lines = ["## E3 打亂時間順序的對照（種子 1–20）", ""]
    rows, missing = [], []
    for seed in range(1, 21):
        path = E3_ROOT / f"seed_{seed:02d}"
        if not (path / "statistical_inference.csv").exists():
            missing.append(seed)
            continue
        _, pooled = load_run(path)
        rows.append({"seed": seed, **pooled})
    if missing:
        lines.append(f"- 沒有輸出的種子：{missing}（失敗或未執行；失敗訊息見執行紀錄）。")
    if not rows:
        return lines + ["- 沒有可彙整的結果。", ""]
    frame = pd.DataFrame(rows)
    diffs = frame["difference"].to_numpy()
    quartiles = np.percentile(diffs, [0, 25, 50, 75, 100])
    below_formal = int((diffs < formal_pooled["difference"]).sum())
    lines += POOLED_HEADER + [pooled_line(f"seed {r.seed:02d}", r._asdict()) for r in frame.itertuples()]
    lines += [
        "",
        f"- 合併成本差（各自對 no-review）的分布：最小 {quartiles[0]:+,.1f}、Q1 {quartiles[1]:+,.1f}、中位數 {quartiles[2]:+,.1f}、Q3 {quartiles[3]:+,.1f}、最大 {quartiles[4]:+,.1f}（n = {len(diffs)}）。",
        f"- 正式時序結果 {formal_pooled['difference']:+,.1f} 高於 {below_formal} / {len(diffs)} 次打亂結果。",
        f"- 差 < 0 的次數：{int((diffs < 0).sum())}；差 ≥ 0 的次數：{int((diffs >= 0).sum())}。",
        "- 20 次共用同一個母體、彼此高度相關，不能當成獨立樣本做檢定。",
        "",
    ]
    if len(diffs) == 20 and (diffs < 0).sum() >= 15:
        sentence = "在相同成本、上限與候選下，打亂時間順序後程序多半有正效益；這與時間結構是時序結果不佳的原因之一相符"
    elif len(diffs) == 20 and (diffs >= 0).sum() >= 15:
        sentence = "即使打亂時間順序，這個成本與上限設定下也沒有正效益；時序結果不佳不能主要歸因於時間順序"
    elif len(diffs) == 20:
        sentence = "結果不一致"
    else:
        sentence = "種子不齊 20 次，規則不適用"
    lines += [f"**事前規則套用結果：** {sentence}。", ""]
    return lines


def e4_section():
    lines = ["## E4 Bootstrap 區塊長度敏感度", ""]
    if not E4_FILE.exists():
        return lines + ["- 沒有輸出。", ""]
    frame = pd.read_csv(E4_FILE)
    lines += ["| 區塊長度 | endpoint | 效果 | 95% CI | raw p | Holm p |", "| ---: | --- | ---: | --- | ---: | ---: |"]
    for row in frame.itertuples():
        lines.append(
            f"| {row.block_length} | {row.metric} | {row.effect_estimate:.6g} | [{row.ci_lower:.6g}, {row.ci_upper:.6g}] "
            f"| {row.raw_p_value:.4f} | {row.adjusted_p_value:.4f} |"
        )
    primary = frame[frame["metric"] == "cost_per_1000_wafers"]
    includes_zero = ((primary["ci_lower"] <= 0) & (primary["ci_upper"] >= 0)).all()
    sentence = (
        "primary 結論對區塊長度不敏感" if includes_zero
        else "有區塊長度的 primary CI 不含 0（如上表）；primary 結論仍以事前設定的 25 為準"
    )
    lines += ["", f"**事前規則套用結果：** {sentence}。", ""]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description="Summarize exploratory analyses E1-E4.")
    parser.add_argument("--output", default=str(REPO_ROOT / "docs" / "exploratory_results_summary.md"))
    args = parser.parse_args(argv)
    formal_windows, formal_pooled = load_run(FORMAL)
    lines = [
        "# 探索性分析 E1–E4 結果摘要（自動產生）",
        "",
        "- 由 `scripts/summarize_exploratory_results.py` 從結果目錄產生，請勿手動修改數字；重新執行腳本即可更新。",
        "- 全部是 **post hoc、exploratory** 分析（規格見 `docs/exploratory_analysis_plan.md`）。不做顯著性宣稱，不取代或改寫 primary endpoint。",
        "- 「事前規則套用結果」只是把計畫第 4 節寫定的規則機械地套用，選出描述用的句子；判讀與寫入稿件由 Fable 5.2 負責。",
        "",
    ]
    e1_lines, e1_runs = e1_section(formal_windows, formal_pooled)
    lines += e1_lines + e2_section(e1_runs) + e3_section(formal_pooled) + e4_section()
    Path(args.output).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
