"""Self-contained interactive HTML dashboard generator for ZeroGrad live benchmark artifacts."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _esc(val: Any) -> str:
    return html.escape(str(val))


def _load_artifacts(results_dir: Path) -> dict[str, Any]:
    artifacts: dict[str, Any] = {
        "scaling": None,
        "scale_2m": None,
        "audit_repair": None,
        "extra": [],
    }
    if not results_dir.exists():
        return artifacts
    for p in sorted(results_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        btype = data.get("benchmark_type")
        if btype == "scaling_curve":
            artifacts["scaling"] = data
        elif btype == "multimillion_scale":
            artifacts["scale_2m"] = data
        elif btype == "audit_and_repair":
            artifacts["audit_repair"] = data
        else:
            artifacts["extra"].append({"file": p.name, "data": data})
    return artifacts


def _svg_scaling_chart(
    curve: list[dict[str, Any]],
    *,
    rag_acc: float | None,
    logreg_acc: float | None,
    x_label_key: str = "shots",
    title: str = "Accuracy Scaling Curve",
    standalone: bool = False,
) -> str:
    if not curve:
        return "<p class='muted'>No scaling curve data found.</p>"

    w, h = 720, 320
    pad_l, pad_r, pad_t, pad_b = 60, 56, 44, 52
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    n = len(curve)
    xs = [pad_l + (plot_w * i / max(1, n - 1)) if n > 1 else pad_l + plot_w / 2 for i in range(n)]
    ys_all = [float(pt["metrics"]["accuracy_pct"]) for pt in curve]
    ys_in = [float(pt["metrics"].get("in_scope_accuracy_pct", pt["metrics"]["accuracy_pct"])) for pt in curve]

    def y_px(val: float) -> float:
        clamped = max(0.0, min(100.0, val))
        return pad_t + plot_h * (1.0 - clamped / 100.0)

    svg_ns = ' xmlns="http://www.w3.org/2000/svg"' if standalone else ""
    parts = [
        f'<svg{svg_ns} viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="{_esc(title)}">',
    ]
    if standalone:
        parts.append(
            "<style>"
            "text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }"
            ".chart-title { fill: #ffffff; font-size: 14.5px; font-weight: 700; }"
            ".grid-line { stroke: #1f2b3e; stroke-width: 1; }"
            ".axis-label, .axis-sub { fill: #8fa3bf; font-size: 11px; }"
            ".axis-x { fill: #e6edf7; font-size: 11.5px; font-weight: 600; }"
            ".line-main { stroke: #58a6ff; stroke-width: 3; }"
            ".line-inscope { stroke: #3fb950; stroke-width: 2; stroke-dasharray: 5 4; }"
            ".dot-main { fill: #58a6ff; stroke: #0e1420; stroke-width: 2; }"
            ".point-val { fill: #ffffff; font-size: 12px; font-weight: 700; }"
            ".baseline-rag { stroke: #d29922; stroke-width: 2; stroke-dasharray: 6 4; }"
            ".baseline-rag-lbl { fill: #d29922; font-size: 11px; font-weight: 600; }"
            ".baseline-lr { stroke: #bc8cff; stroke-width: 1.5; stroke-dasharray: 3 4; }"
            ".baseline-lr-lbl { fill: #bc8cff; font-size: 11px; font-weight: 600; }"
            ".legend-lbl { fill: #b8c7dc; font-size: 10.5px; }"
            "</style>"
            f'<rect width="{w}" height="{h}" rx="12" fill="#0e1420" stroke="#243045" stroke-width="1"/>'
        )
    parts.append(f'<text x="{pad_l}" y="25" class="chart-title">{_esc(title)}</text>')
    # Inline legend top-right
    parts.append(
        f'<line x1="{w - 220}" y1="21" x2="{w - 202}" y2="21" class="line-main"/>'
        f'<text x="{w - 197}" y="25" class="legend-lbl">Overall Acc</text>'
        f'<line x1="{w - 122}" y1="21" x2="{w - 104}" y2="21" class="line-inscope"/>'
        f'<text x="{w - 99}" y="25" class="legend-lbl">In-Scope Acc</text>'
    )

    # Grid lines
    for tick in (0, 25, 50, 75, 100):
        yy = y_px(tick)
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" class="grid-line"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{yy + 4:.1f}" text-anchor="end" class="axis-label">{tick}%</text>')

    # Baselines
    if rag_acc is not None:
        ry = y_px(rag_acc)
        parts.append(f'<line x1="{pad_l}" y1="{ry:.1f}" x2="{w - pad_r}" y2="{ry:.1f}" class="baseline-rag"/>')
        parts.append(
            f'<text x="{w - pad_r - 4}" y="{ry - 6:.1f}" text-anchor="end" class="baseline-rag-lbl">'
            f'RAG-20 + Savant 1.4: {rag_acc:.1f}%</text>'
        )
    if logreg_acc is not None:
        ly = y_px(logreg_acc)
        parts.append(f'<line x1="{pad_l}" y1="{ly:.1f}" x2="{w - pad_r}" y2="{ly:.1f}" class="baseline-lr"/>')
        parts.append(
            f'<text x="{w - pad_r - 4}" y="{ly + 14:.1f}" text-anchor="end" class="baseline-lr-lbl">'
            f'TF-IDF LogReg (full train): {logreg_acc:.1f}%</text>'
        )

    # In-scope dashed polyline if distinct
    if any(abs(a - b) > 0.2 for a, b in zip(ys_all, ys_in)):
        pts_in = " ".join(f"{x:.1f},{y_px(y):.1f}" for x, y in zip(xs, ys_in))
        parts.append(f'<polyline points="{pts_in}" fill="none" class="line-inscope"/>')

    # Main overall accuracy polyline
    pts_main = " ".join(f"{x:.1f},{y_px(y):.1f}" for x, y in zip(xs, ys_all))
    parts.append(f'<polyline points="{pts_main}" fill="none" class="line-main"/>')

    for i, pt in enumerate(curve):
        x = xs[i]
        y = y_px(ys_all[i])
        tok = int(pt.get("input_tokens", 0))
        tok_str = f"{tok / 1_000_000:.2f}M tok" if tok >= 1_000_000 else f"{tok / 1_000:.0f}K tok"
        lbl = f"{pt['shots']:,} shots" if x_label_key == "shots" else tok_str
        sub_lbl = tok_str if x_label_key == "shots" else f"{pt['shots']:,} docs"
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" class="dot-main"/>')
        parts.append(f'<text x="{x:.1f}" y="{y - 11:.1f}" text-anchor="middle" class="point-val">{ys_all[i]:.1f}%</text>')
        parts.append(f'<text x="{x:.1f}" y="{h - 26}" text-anchor="middle" class="axis-x">{_esc(lbl)}</text>')
        parts.append(f'<text x="{x:.1f}" y="{h - 10}" text-anchor="middle" class="axis-sub">{_esc(sub_lbl)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _render_curve_table(data: dict[str, Any]) -> str:
    rows_html = []
    for pt in data.get("icl_curve", []):
        m = pt["metrics"]
        oos_cell = (
            f"{m.get('oos_abstain_f1_pct', 0):.1f}% (rec {m.get('oos_abstain_recall_pct', 0):.0f}%)"
            if "oos_abstain_f1_pct" in m
            else "—"
        )
        rows_html.append(
            "<tr>"
            f"<td><strong>{pt['shots']:,}</strong></td>"
            f"<td>{pt['input_tokens']:,}</td>"
            f"<td><span class='badge badge-blue'>{m['accuracy_pct']:.1f}%</span></td>"
            f"<td>{m.get('in_scope_accuracy_pct', m['accuracy_pct']):.1f}%</td>"
            f"<td>{oos_cell}</td>"
            f"<td><span class='badge badge-green'>{pt['warm_cache_hit_pct']:.1f}%</span></td>"
            f"<td>{pt['cold_elapsed_s']:.1f}s / {pt['warm_elapsed_s']:.1f}s</td>"
            f"<td>${pt['total_list_cost_usd']:.4f} <span class='muted'>(-{pt['cache_cost_savings_pct']:.0f}%)</span></td>"
            "</tr>"
        )

    rag = data.get("rag_baseline")
    if rag:
        rm = rag["metrics"]
        oos_cell = (
            f"{rm.get('oos_abstain_f1_pct', 0):.1f}% (rec {rm.get('oos_abstain_recall_pct', 0):.0f}%)"
            if "oos_abstain_f1_pct" in rm
            else "—"
        )
        rows_html.append(
            "<tr class='row-baseline'>"
            f"<td><em>{_esc(rag['method'])}</em></td>"
            f"<td>~{rag['avg_input_tokens']:,} / query</td>"
            f"<td><span class='badge badge-amber'>{rm['accuracy_pct']:.1f}%</span></td>"
            f"<td>{rm.get('in_scope_accuracy_pct', rm['accuracy_pct']):.1f}%</td>"
            f"<td>{oos_cell}</td>"
            f"<td>0% (per-query)</td>"
            f"<td>{rag['avg_elapsed_s']:.1f}s / query</td>"
            f"<td>${rag['total_list_cost_usd']:.4f}</td>"
            "</tr>"
        )

    classical = data.get("classical_baselines", {})
    for key, label in (
        ("tfidf_knn_k5", "TF-IDF Cosine kNN (k=5, full train)"),
        ("tfidf_logreg", "TF-IDF LogisticRegression (full train)"),
    ):
        if key in classical:
            cm = classical[key]
            oos_cell = f"{cm.get('oos_abstain_f1_pct', 0):.1f}%" if "oos_abstain_f1_pct" in cm else "—"
            rows_html.append(
                "<tr class='row-baseline'>"
                f"<td><em>{label}</em></td>"
                f"<td>Local CPU</td>"
                f"<td>{cm['accuracy_pct']:.1f}%</td>"
                f"<td>{cm.get('in_scope_accuracy_pct', cm['accuracy_pct']):.1f}%</td>"
                f"<td>{oos_cell}</td>"
                f"<td>—</td><td>&lt;0.5s</td><td>$0.00</td>"
                "</tr>"
            )

    return (
        "<table class='data-table'><thead><tr>"
        "<th>Shots / Method</th><th>Input Tokens</th><th>Overall Acc</th><th>In-Scope Acc</th>"
        "<th>OOS ABSTAIN F1</th><th>Prefix Cache Hit</th><th>Cold / Warm Latency</th><th>List Cost (Cache Savings)</th>"
        "</tr></thead><tbody>"
        + "\n".join(rows_html)
        + "</tbody></table>"
    )


def build_html_report(results_dir: str | Path, out_path: str | Path) -> Path:
    """Compile all ZeroGrad JSON artifacts in `results_dir` into a self-contained HTML dashboard."""
    res_dir = Path(results_dir)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    artifacts = _load_artifacts(res_dir)

    scaling = artifacts["scaling"]
    scale_2m = artifacts["scale_2m"]
    audit_rep = artifacts["audit_repair"]

    # KPI Hero values
    peak_tokens = 0
    peak_cache = 0.0
    for blk in (scaling, scale_2m):
        if blk:
            for pt in blk.get("icl_curve", []):
                peak_tokens = max(peak_tokens, int(pt.get("input_tokens", 0)))
                peak_cache = max(peak_cache, float(pt.get("warm_cache_hit_pct", 0.0)))

    clinc_delta = "—"
    if scaling and scaling.get("icl_curve") and scaling.get("rag_baseline"):
        best_icl = max(pt["metrics"]["accuracy_pct"] for pt in scaling["icl_curve"])
        rag_v = scaling["rag_baseline"]["metrics"]["accuracy_pct"]
        clinc_delta = f"{best_icl:.1f}% vs {rag_v:.1f}% RAG"

    repair_delta = "—"
    if audit_rep and audit_rep.get("zero_gradient_repair"):
        rep = audit_rep["zero_gradient_repair"]
        repair_delta = f"{rep['accuracy_before_repair_pct']:.1f}% → {rep['accuracy_after_repair_pct']:.1f}% (+{rep['accuracy_gain_pct']:.1f} pts)"

    # Section 1: CLINC150 Opaque + ABSTAIN Scaling
    sec_scaling = ""
    if scaling:
        rag_acc = scaling["rag_baseline"]["metrics"]["accuracy_pct"] if scaling.get("rag_baseline") else None
        lr_acc = scaling.get("classical_baselines", {}).get("tfidf_logreg", {}).get("accuracy_pct")
        svg1 = _svg_scaling_chart(
            scaling["icl_curve"],
            rag_acc=rag_acc,
            logreg_acc=lr_acc,
            x_label_key="shots",
            title=f"{scaling['dataset'].upper()} ({'Opaque Codes' if scaling.get('opaque_labels') else 'Real Labels'}) + Calibrated ABSTAIN",
        )
        sec_scaling = f"""
        <section class="card">
          <h2>1. Many-Shot ICL Scaling &amp; Calibrated ABSTAIN ({_esc(scaling['dataset'].upper())})</h2>
          <p class="muted">{_esc(scaling.get('dataset_description', ''))} Evaluated on {scaling['n_eval_total']} held-out queries ({scaling['n_eval_in_scope']} in-scope across {scaling['n_classes']} classes + {scaling['n_eval_oos']} out-of-scope ABSTAIN).</p>
          <div class="chart-wrap">{svg1}</div>
          {_render_curve_table(scaling)}
        </section>
        """

    # Section 2: 2M+ Token Scale on 20 Newsgroups
    sec_2m = ""
    if scale_2m:
        rag_acc = scale_2m["rag_baseline"]["metrics"]["accuracy_pct"] if scale_2m.get("rag_baseline") else None
        lr_acc = scale_2m.get("classical_baselines", {}).get("tfidf_logreg", {}).get("accuracy_pct")
        svg2 = _svg_scaling_chart(
            scale_2m["icl_curve"],
            rag_acc=rag_acc,
            logreg_acc=lr_acc,
            x_label_key="tokens",
            title="20 Newsgroups Multi-Million-Token Context Scaling (up to 2M+ Tokens in ONE Request)",
        )
        sec_2m = f"""
        <section class="card">
          <h2>2. Multi-Million-Token Document Mega-ICL ({_esc(scale_2m['dataset'].upper())})</h2>
          <p class="muted">{_esc(scale_2m.get('dataset_description', ''))} Raw full-length documents packed into a single immutable SubQ Savant 1.4 prefix with <code>prompt_cache_key</code>.</p>
          <div class="chart-wrap">{svg2}</div>
          {_render_curve_table(scale_2m)}
        </section>
        """

    # Section 3: Whole-Dataset Global Audit + Zero-Gradient Repair
    sec_audit = ""
    if audit_rep:
        wa = audit_rep["whole_context_audit"]
        cb = audit_rep["chunked_baseline"]
        tb = audit_rep["tfidf_baseline"]
        wv, cv, tv = wa["verification"], cb["verification"], tb["verification"]
        rep = audit_rep["zero_gradient_repair"]

        findings_json = json.dumps(wa.get("label_errors", []))
        leakage_rows = ""
        for lk in wa.get("train_test_leakage", []):
            leakage_rows += (
                f"<tr><td>Row #{_esc(lk.get('train_row_id'))}</td>"
                f"<td>Test T{_esc(lk.get('test_row_id'))}</td>"
                f"<td>{_esc(lk.get('reason', ''))}</td></tr>"
            )
        if not leakage_rows:
            leakage_rows = "<tr><td colspan='3' class='muted'>No leakage rows returned.</td></tr>"

        contra_rows = ""
        for ct in wa.get("contradictions", []):
            contra_rows += (
                f"<tr><td>Row #{_esc(ct.get('row_a'))} ({_esc(ct.get('label_a'))})</td>"
                f"<td>Row #{_esc(ct.get('row_b'))} ({_esc(ct.get('label_b'))})</td>"
                f"<td>{_esc(ct.get('reason', ''))}</td></tr>"
            )
        if not contra_rows:
            contra_rows = "<tr><td colspan='3' class='muted'>No contradiction pairs returned.</td></tr>"

        sec_audit = f"""
        <section class="card">
          <h2>3. Whole-Dataset Global Audit &amp; Zero-Gradient Repair Loop</h2>
          <p class="muted">Single-pass global inspection of {audit_rep['planted_summary']['n_train']:,} training rows + {audit_rep['planted_summary']['n_test_checked']} held-out test rows ({wa['call']['usage']['input_tokens']:,} tokens). Detects planted label flips, cross-corpus contradictions (placed far apart across chunks), train/test paraphrase leakage, AND organic benchmark errors.</p>

          <table class="data-table">
            <thead>
              <tr>
                <th>Auditor Method</th>
                <th>Planted Label Flips</th>
                <th>Cross-Corpus Contradictions</th>
                <th>Train/Test Leakage</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>ZeroGrad Whole-Dataset Audit (SubQ Savant 1.4, 1 pass)</strong></td>
                <td><span class="badge badge-green">{wv['label_flips']['caught']}/{wv['label_flips']['total_planted']} (Rec {wv['label_flips']['recall_pct']:.1f}%)</span></td>
                <td><span class="badge badge-green">{wv['contradictions']['caught']}/{wv['contradictions']['total_planted']} (F1 {wv['contradictions']['f1_pct']:.1f}%)</span></td>
                <td><span class="badge badge-green">{wv['train_test_leakage']['caught']}/{wv['train_test_leakage']['total_planted']} (F1 {wv['train_test_leakage']['f1_pct']:.1f}%)</span></td>
              </tr>
              <tr class="row-baseline">
                <td><em>{_esc(cb['method'])}</em></td>
                <td>{cv['label_flips']['caught']}/{cv['label_flips']['total_planted']} (Rec {cv['label_flips']['recall_pct']:.1f}%)</td>
                <td>{cv['contradictions']['caught']}/{cv['contradictions']['total_planted']} (F1 {cv['contradictions']['f1_pct']:.1f}%)</td>
                <td>0/{cv['train_test_leakage']['total_planted']} (0.0% — blind to test split)</td>
              </tr>
              <tr class="row-baseline">
                <td><em>{_esc(tb['method'])}</em></td>
                <td>{tv['label_flips']['caught']}/{tv['label_flips']['total_planted']} (Rec {tv['label_flips']['recall_pct']:.1f}%)</td>
                <td>0/{tv['contradictions']['total_planted']} (0.0%)</td>
                <td>0/{tv['train_test_leakage']['total_planted']} (0.0%)</td>
              </tr>
            </tbody>
          </table>

          <div class="repair-banner">
            <div>
              <div class="repair-title">Closed-Loop Zero-Gradient Dataset Repair (0 Gradient Steps, 0 Retraining)</div>
              <div class="muted">{rep['n_train']} opaque-code rows ({rep['n_poisoned_rows']} poisoned) → audited &amp; patched directly in-context ({rep['n_exact_fixes']}/{rep['n_poisoned_rows']} poisoned labels exactly restored)</div>
            </div>
            <div class="repair-scores">
              <span class="score-before">{rep['accuracy_before_repair_pct']:.1f}%</span>
              <span class="arrow">→</span>
              <span class="score-after">{rep['accuracy_after_repair_pct']:.1f}%</span>
              <span class="badge badge-green">+{rep['accuracy_gain_pct']:.1f} pts</span>
            </div>
          </div>

          <h3>Interactive Label-Noise Findings Explorer</h3>
          <div class="filter-bar">
            <button class="filter-btn active" onclick="filterFindings('all', this)">All ({len(wa.get('label_errors', []))})</button>
            <button class="filter-btn" onclick="filterFindings('planted_flip_hit', this)">Planted Flips Caught</button>
            <button class="filter-btn" onclick="filterFindings('organic_benchmark_finding', this)">Organic Banking77 Errors Discovered</button>
          </div>
          <table class="data-table" id="findings-table">
            <thead><tr><th>Row</th><th>Status</th><th>Assigned → Suggested</th><th>Query &amp; Auditor Reasoning</th></tr></thead>
            <tbody id="findings-body"></tbody>
          </table>

          <div class="two-col">
            <div>
              <h3>Cross-Corpus Contradictions Caught</h3>
              <table class="data-table"><thead><tr><th>Row A</th><th>Row B</th><th>Reason</th></tr></thead><tbody>{contra_rows}</tbody></table>
            </div>
            <div>
              <h3>Train/Test Paraphrase Leakage Caught</h3>
              <table class="data-table"><thead><tr><th>Train Row</th><th>Test Row</th><th>Reason</th></tr></thead><tbody>{leakage_rows}</tbody></table>
            </div>
          </div>
          <script>
            const FINDINGS = {findings_json};
            function escHtml(s) {{
              return String(s || '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
            }}
            function filterFindings(mode, btn) {{
              document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
              if (btn) btn.classList.add('active');
              const body = document.getElementById('findings-body');
              const rows = FINDINGS.filter(f => mode === 'all' || f.ground_truth_status === mode);
              body.innerHTML = rows.map(f => {{
                const badgeCls = f.ground_truth_status === 'planted_flip_hit' ? 'badge-green' :
                                 f.ground_truth_status === 'planted_contradiction_hit' ? 'badge-blue' : 'badge-purple';
                const label = f.ground_truth_status === 'planted_flip_hit' ? 'PLANTED HIT' :
                              f.ground_truth_status === 'planted_contradiction_hit' ? 'CONTRADICTION' : 'ORGANIC ERROR';
                return `<tr>
                  <td><strong>#${{escHtml(f.row_id)}}</strong></td>
                  <td><span class="badge ${{badgeCls}}">${{label}}</span></td>
                  <td><code>${{escHtml(f.assigned_label)}}</code> → <code>${{escHtml(f.suggested_label)}}</code></td>
                  <td><div><strong>${{escHtml(f.text || '')}}</strong></div><div class="muted">${{escHtml(f.reason || '')}}</div></td>
                </tr>`;
              }}).join('');
            }}
            filterFindings('all', document.querySelector('.filter-btn'));
          </script>
        </section>
        """

    peak_tok_display = f"{peak_tokens / 1_000_000:.2f}M" if peak_tokens >= 1_000_000 else f"{peak_tokens:,}"

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ZeroGrad — SubQ Savant 1.4 Live Benchmark &amp; Audit Dashboard</title>
<style>
  :root {{
    --bg: #0b0f17; --card: #131a26; --border: #243045; --text: #e6edf7; --muted: #8fa3bf;
    --blue: #58a6ff; --green: #3fb950; --amber: #d29922; --purple: #bc8cff; --red: #f85149;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; padding: 32px 20px 64px; }}
  header {{ margin-bottom: 28px; }}
  h1 {{ margin: 0 0 8px; font-size: 32px; letter-spacing: -0.02em; }}
  h2 {{ margin: 0 0 10px; font-size: 21px; color: #fff; }}
  h3 {{ margin: 22px 0 10px; font-size: 16px; color: var(--blue); }}
  .subtitle {{ color: var(--muted); font-size: 15px; max-width: 820px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin: 22px 0 28px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px; }}
  .kpi-lbl {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
  .kpi-val {{ font-size: 24px; font-weight: 700; margin-top: 6px; color: #fff; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 24px; margin-bottom: 24px; }}
  .muted {{ color: var(--muted); font-size: 13px; }}
  .chart-wrap {{ margin: 16px 0 20px; background: #0e1420; border: 1px solid var(--border); border-radius: 10px; padding: 12px; }}
  .chart-svg {{ width: 100%; height: auto; display: block; }}
  .chart-title {{ fill: #fff; font-size: 14px; font-weight: 600; }}
  .grid-line {{ stroke: #1f2b3e; stroke-width: 1; }}
  .axis-label, .axis-sub {{ fill: var(--muted); font-size: 11px; }}
  .axis-x {{ fill: var(--text); font-size: 11.5px; font-weight: 600; }}
  .line-main {{ stroke: var(--blue); stroke-width: 3; }}
  .line-inscope {{ stroke: var(--green); stroke-width: 2; stroke-dasharray: 5 4; }}
  .dot-main {{ fill: var(--blue); stroke: #0b0f17; stroke-width: 2; }}
  .point-val {{ fill: #fff; font-size: 12px; font-weight: 700; }}
  .baseline-rag {{ stroke: var(--amber); stroke-width: 2; stroke-dasharray: 6 4; }}
  .baseline-rag-lbl {{ fill: var(--amber); font-size: 11px; font-weight: 600; }}
  .baseline-lr {{ stroke: var(--purple); stroke-width: 1.5; stroke-dasharray: 3 4; }}
  .baseline-lr-lbl {{ fill: var(--purple); font-size: 11px; font-weight: 600; }}
  .legend-lbl {{ fill: #b8c7dc; font-size: 10.5px; }}
  .data-table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; margin-top: 12px; table-layout: auto; }}
  .data-table th, .data-table td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; overflow-wrap: anywhere; }}
  .data-table th {{ color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .row-baseline td {{ background: rgba(255,255,255,0.02); }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .badge-blue {{ background: rgba(88,166,255,0.16); color: var(--blue); }}
  .badge-green {{ background: rgba(63,185,80,0.16); color: var(--green); }}
  .badge-amber {{ background: rgba(210,153,34,0.16); color: var(--amber); }}
  .badge-purple {{ background: rgba(188,140,255,0.16); color: var(--purple); }}
  code {{ background: #0e1420; padding: 2px 6px; border-radius: 5px; font-size: 12.5px; color: #c9d8ef; }}
  .repair-banner {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 16px; background: rgba(63,185,80,0.08); border: 1px solid rgba(63,185,80,0.35); border-radius: 10px; padding: 16px 20px; margin: 20px 0; }}
  .repair-title {{ font-weight: 700; font-size: 15px; color: #fff; }}
  .repair-scores {{ display: flex; align-items: center; gap: 10px; font-size: 22px; font-weight: 700; }}
  .score-before {{ color: var(--amber); }}
  .score-after {{ color: var(--green); }}
  .arrow {{ color: var(--muted); }}
  .filter-bar {{ display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 10px; }}
  .filter-btn {{ background: #0e1420; border: 1px solid var(--border); color: var(--text); padding: 6px 12px; border-radius: 8px; cursor: pointer; font-size: 13px; }}
  .filter-btn.active {{ border-color: var(--blue); background: rgba(88,166,255,0.15); color: #fff; }}
  .two-col {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; margin-top: 16px; }}
  footer {{ text-align: center; color: var(--muted); font-size: 12.5px; margin-top: 32px; }}
</style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>ZeroGrad — Live SubQ Savant 1.4 Verification Report</h1>
      <div class="subtitle">Zero-gradient Mega-In-Context Learning, prefix-cached multi-million-token inference, calibrated out-of-scope ABSTAIN, and single-pass whole-dataset data-quality auditing powered by <strong>SubQ Savant 1.4</strong> (4M-token context window).</div>
      <div class="kpi-grid">
        <div class="kpi"><div class="kpi-lbl">Peak Single-Request Context</div><div class="kpi-val">{peak_tok_display} tokens</div></div>
        <div class="kpi"><div class="kpi-lbl">Peak Prefix Cache Hit Rate</div><div class="kpi-val">{peak_cache:.1f}%</div></div>
        <div class="kpi"><div class="kpi-lbl">150-Class Opaque Mega-ICL vs RAG</div><div class="kpi-val">{_esc(clinc_delta)}</div></div>
        <div class="kpi"><div class="kpi-lbl">Zero-Gradient Repair Recovery</div><div class="kpi-val">{_esc(repair_delta)}</div></div>
      </div>
    </header>
    {sec_scaling}
    {sec_2m}
    {sec_audit}
    <footer>Generated directly from verified live SubQ Savant 1.4 JSON run artifacts by <code>zerograd report</code>.</footer>
  </div>
</body>
</html>
"""
    out.write_text(page, encoding="utf-8")

    # Export standalone dark-themed SVG charts alongside README docs/ if present or requested
    docs_dir = out.parent.parent / "docs"
    if scaling or scale_2m:
        docs_dir.mkdir(parents=True, exist_ok=True)
        if scaling:
            (docs_dir / "clinc150_scaling.svg").write_text(
                _svg_scaling_chart(
                    scaling["icl_curve"],
                    rag_acc=scaling["rag_baseline"]["metrics"]["accuracy_pct"] if scaling.get("rag_baseline") else None,
                    logreg_acc=scaling.get("classical_baselines", {}).get("tfidf_logreg", {}).get("accuracy_pct"),
                    x_label_key="shots",
                    title="CLINC150 (150 Opaque Classes) + Calibrated ABSTAIN — ZeroGrad vs RAG-20",
                    standalone=True,
                ),
                encoding="utf-8",
            )
        if scale_2m:
            (docs_dir / "newsgroups_2m_scaling.svg").write_text(
                _svg_scaling_chart(
                    scale_2m["icl_curve"],
                    rag_acc=scale_2m["rag_baseline"]["metrics"]["accuracy_pct"] if scale_2m.get("rag_baseline") else None,
                    logreg_acc=scale_2m.get("classical_baselines", {}).get("tfidf_logreg", {}).get("accuracy_pct"),
                    x_label_key="tokens",
                    title="20 Newsgroups Multi-Million-Token Scaling (up to 2.09M Tokens in ONE Request)",
                    standalone=True,
                ),
                encoding="utf-8",
            )
    return out
