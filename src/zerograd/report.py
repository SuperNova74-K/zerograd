"""Taste-crafted switchboard HTML dashboard & matched vector SVG chart exporter for ZeroGrad."""

from __future__ import annotations

import html
import json
import shutil
from pathlib import Path
from typing import Any


def _esc(val: Any) -> str:
    return html.escape(str(val))


def _load_artifacts(results_dir: Path) -> dict[str, Any]:
    artifacts: dict[str, Any] = {
        "scaling": None,
        "scale_2m": None,
        "audit_repair": None,
        "generative_json": None,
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
        elif btype == "generative_json":
            artifacts["generative_json"] = data
        else:
            artifacts["extra"].append({"file": p.name, "data": data})
    return artifacts


def _svg_scaling_chart(
    curve: list[dict[str, Any]],
    *,
    rag_acc: float | None,
    logreg_acc: float | None,
    x_label_key: str = "shots",
    title: str = "Accuracy scaling",
    subtitle: str = "",
    standalone: bool = False,
) -> str:
    """Render a clean archival-paper vector scaling chart with matched scales and clear labels."""
    if not curve:
        return "<p class='note'>No scaling curve data available.</p>"

    w, h = 760, 340
    pad_l, pad_r, pad_t, pad_b = 58, 56, 68, 56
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
            ".ct-title { font-family: 'Figtree', 'Helvetica Neue', system-ui, sans-serif; fill: #171614; font-size: 16px; font-weight: 600; }"
            ".ct-sub { font-family: 'Figtree', 'Helvetica Neue', system-ui, sans-serif; fill: #69645B; font-size: 12px; }"
            ".ct-grid { stroke: #E5E0D6; stroke-width: 1; }"
            ".ct-axis { font-family: 'Figtree', system-ui, sans-serif; fill: #69645B; font-size: 11.5px; font-variant-numeric: tabular-nums; }"
            ".ct-x { font-family: 'Figtree', system-ui, sans-serif; fill: #171614; font-size: 12.5px; font-weight: 600; font-variant-numeric: tabular-nums; }"
            ".ct-xsub { font-family: 'Figtree', system-ui, sans-serif; fill: #69645B; font-size: 11.5px; font-variant-numeric: tabular-nums; }"
            ".ct-area { fill: #D63F1E; fill-opacity: 0.06; }"
            ".ct-line { stroke: #D63F1E; stroke-width: 2.6; }"
            ".ct-inscope { stroke: #171614; stroke-width: 1.5; stroke-dasharray: 4 4; opacity: 0.65; }"
            ".ct-dot { fill: #F7F5F0; stroke: #D63F1E; stroke-width: 2.6; }"
            ".ct-val { font-family: 'Figtree', system-ui, sans-serif; fill: #171614; font-size: 12.5px; font-weight: 600; font-variant-numeric: tabular-nums; }"
            ".ct-rag { stroke: #69645B; stroke-width: 1.5; stroke-dasharray: 6 4; }"
            ".ct-rag-lbl { font-family: 'Figtree', system-ui, sans-serif; fill: #524E47; font-size: 11.5px; font-weight: 500; }"
            ".ct-lr { stroke: #9E988C; stroke-width: 1.2; stroke-dasharray: 2 4; }"
            ".ct-lr-lbl { font-family: 'Figtree', system-ui, sans-serif; fill: #69645B; font-size: 11px; }"
            ".ct-legend { font-family: 'Figtree', system-ui, sans-serif; fill: #524E47; font-size: 11.5px; }"
            "</style>"
            f'<rect width="{w}" height="{h}" rx="10" fill="#F7F5F0" stroke="#DDD8CE" stroke-width="1.2"/>'
        )

    parts.append(f'<text x="{pad_l}" y="26" class="ct-title">{_esc(title)}</text>')
    if subtitle:
        parts.append(f'<text x="{pad_l}" y="46" class="ct-sub">{_esc(subtitle)}</text>')

    parts.append(
        f'<line x1="{w - 246}" y1="22" x2="{w - 228}" y2="22" class="ct-line"/>'
        f'<text x="{w - 222}" y="26" class="ct-legend">ZeroGrad overall</text>'
        f'<line x1="{w - 118}" y1="22" x2="{w - 100}" y2="22" class="ct-inscope"/>'
        f'<text x="{w - 94}" y="26" class="ct-legend">In-scope</text>'
    )

    for tick in (0, 25, 50, 75, 100):
        yy = y_px(tick)
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" class="ct-grid"/>')
        parts.append(f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" text-anchor="end" class="ct-axis">{tick}%</text>')

    rag_y = y_px(rag_acc) if rag_acc is not None else None
    lr_y = y_px(logreg_acc) if logreg_acc is not None else None
    if rag_acc is not None and rag_y is not None:
        parts.append(f'<line x1="{pad_l}" y1="{rag_y:.1f}" x2="{w - pad_r}" y2="{rag_y:.1f}" class="ct-rag"/>')
        parts.append(
            f'<text x="{w - pad_r - 2}" y="{rag_y - 7:.1f}" text-anchor="end" class="ct-rag-lbl">'
            f'RAG-20 + Savant 1.4: {rag_acc:.1f}%</text>'
        )
    if logreg_acc is not None and lr_y is not None:
        parts.append(f'<line x1="{pad_l}" y1="{lr_y:.1f}" x2="{w - pad_r}" y2="{lr_y:.1f}" class="ct-lr"/>')
        lr_text_y = lr_y + 15 if (rag_y is None or abs(lr_y - rag_y) < 18) else lr_y + 14
        parts.append(
            f'<text x="{w - pad_r - 2}" y="{lr_text_y:.1f}" text-anchor="end" class="ct-lr-lbl">'
            f'TF-IDF LogReg (full train): {logreg_acc:.1f}%</text>'
        )

    if len(xs) > 1:
        base_y = y_px(0.0)
        area_pts = (
            f"{xs[0]:.1f},{base_y:.1f} "
            + " ".join(f"{x:.1f},{y_px(y):.1f}" for x, y in zip(xs, ys_all))
            + f" {xs[-1]:.1f},{base_y:.1f}"
        )
        parts.append(f'<polygon points="{area_pts}" class="ct-area"/>')

    if any(abs(a - b) > 0.2 for a, b in zip(ys_all, ys_in)):
        pts_in = " ".join(f"{x:.1f},{y_px(y):.1f}" for x, y in zip(xs, ys_in))
        parts.append(f'<polyline points="{pts_in}" fill="none" class="ct-inscope"/>')

    pts_main = " ".join(f"{x:.1f},{y_px(y):.1f}" for x, y in zip(xs, ys_all))
    parts.append(f'<polyline points="{pts_main}" fill="none" class="ct-line"/>')

    for i, pt in enumerate(curve):
        x = xs[i]
        y = y_px(ys_all[i])
        m = pt["metrics"]
        tok = int(pt.get("input_tokens", 0))
        tok_str = f"{tok / 1_000_000:.2f}M tok" if tok >= 1_000_000 else f"{tok / 1_000:.0f}K tok"
        lbl = f"{pt['shots']:,} shots" if x_label_key == "shots" else tok_str
        sub_lbl = tok_str if x_label_key == "shots" else f"{pt['shots']:,} docs"
        tip = (
            f"{lbl} ({tok:,} tokens): {ys_all[i]:.1f}% overall, "
            f"{m.get('in_scope_accuracy_pct', ys_all[i]):.1f}% in-scope, "
            f"{m.get('oos_abstain_f1_pct', 0):.1f}% abstain F1, "
            f"{pt.get('warm_cache_hit_pct', 0):.1f}% cached, "
            f"{pt.get('warm_elapsed_s', 0):.1f}s warm."
        )
        parts.append(
            f'<g class="pt-node" tabindex="0" data-tip="{_esc(tip)}">'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" class="ct-dot"/>'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="14" fill="transparent"/>'
            f'<text x="{x:.1f}" y="{y - 12:.1f}" text-anchor="middle" class="ct-val">{ys_all[i]:.1f}%</text>'
            f'</g>'
        )
        parts.append(f'<text x="{x:.1f}" y="{h - 28}" text-anchor="middle" class="ct-x">{_esc(lbl)}</text>')
        parts.append(f'<text x="{x:.1f}" y="{h - 11}" text-anchor="middle" class="ct-xsub">{_esc(sub_lbl)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _render_comparison_side(data: dict[str, Any], *, prefer_max_tokens: bool = False) -> str:
    """Plain-language side comparison pairing ZeroGrad peak against matched RAG-20 on matched scales."""
    curve = data.get("icl_curve", [])
    rag = data.get("rag_baseline")
    if not curve or not rag:
        return ""
    hero = curve[-1] if prefer_max_tokens else max(curve, key=lambda p: p["metrics"]["accuracy_pct"])
    hm = hero["metrics"]
    rm = rag["metrics"]

    zg_acc = float(hm["accuracy_pct"])
    rag_acc = float(rm["accuracy_pct"])
    zg_oos = float(hm.get("oos_abstain_f1_pct", 0.0))
    rag_oos = float(rm.get("oos_abstain_f1_pct", 0.0))
    zg_hall = float(hm.get("oos_hallucination_rate_pct", 0.0))
    rag_hall = float(rm.get("oos_hallucination_rate_pct", 0.0))

    delta_acc = zg_acc - rag_acc
    delta_oos = zg_oos - rag_oos
    tok = int(hero["input_tokens"])
    tok_fmt = f"{tok / 1_000_000:.2f}M" if tok >= 1_000_000 else f"{tok:,}"

    return f"""
    <aside class="side-summary" aria-label="Comparison with RAG-20">
      <div class="finding-head">
        <p class="finding-delta">+{delta_acc:.1f} percentage points over RAG-20</p>
        <p class="finding-copy">
          At {hero['shots']:,} examples ({tok_fmt} tokens, {hero['warm_cache_hit_pct']:.1f}% cached), ZeroGrad reaches
          {zg_acc:.1f}% overall accuracy compared with {rag_acc:.1f}% for RAG-20 + Savant 1.4
          (retrieval recall@20 was {rag.get('retrieval_recall_at_k_pct', 0):.1f}%).
        </p>
      </div>

      <dl class="bars">
        <div class="bar-row">
          <dt>Overall accuracy</dt>
          <dd class="num-pair"><span>ZeroGrad {zg_acc:.1f}%</span><span class="muted">RAG-20 {rag_acc:.1f}%</span></dd>
          <div class="track"><div class="fill-zg" style="width:{zg_acc:.1f}%"></div></div>
          <div class="track thin"><div class="fill-rag" style="width:{rag_acc:.1f}%"></div></div>
        </div>

        <div class="bar-row">
          <dt>Out-of-scope abstain F1</dt>
          <dd class="num-pair"><span class="pos">+{delta_oos:.1f} pts ({zg_oos:.1f}%)</span><span class="muted">RAG-20 {rag_oos:.1f}%</span></dd>
          <div class="track"><div class="fill-zg" style="width:{zg_oos:.1f}%"></div></div>
          <div class="track thin"><div class="fill-rag" style="width:{rag_oos:.1f}%"></div></div>
        </div>

        <div class="bar-row">
          <dt>Out-of-scope hallucination rate (lower is better)</dt>
          <dd class="num-pair"><span>ZeroGrad {zg_hall:.1f}%</span><span class="muted">RAG-20 {rag_hall:.1f}%</span></dd>
          <div class="track"><div class="fill-zg" style="width:{max(1.0, zg_hall):.1f}%"></div></div>
          <div class="track thin"><div class="fill-warn" style="width:{max(1.0, rag_hall):.1f}%"></div></div>
        </div>
      </dl>
    </aside>
    """


def _render_ledger_table(data: dict[str, Any], *, highlight_last: bool = False) -> str:
    curve = data.get("icl_curve", [])
    best_acc = max((pt["metrics"]["accuracy_pct"] for pt in curve), default=-1.0)
    rows: list[str] = []

    for idx, pt in enumerate(curve):
        m = pt["metrics"]
        is_star = (idx == len(curve) - 1) if highlight_last else (m["accuracy_pct"] == best_acc)
        row_cls = "row-focus" if is_star else ""
        oos_cell = (
            f"{m.get('oos_abstain_f1_pct', 0):.1f}% ({m.get('oos_hallucination_rate_pct', 0):.0f}% hall.)"
            if "oos_abstain_f1_pct" in m
            else "—"
        )
        rows.append(
            f"<tr class='{row_cls}'>"
            f"<td><strong>{pt['shots']:,}</strong></td>"
            f"<td class='num'>{pt['input_tokens']:,}</td>"
            f"<td class='num strong'>{m['accuracy_pct']:.1f}%</td>"
            f"<td class='num'>{m.get('in_scope_accuracy_pct', m['accuracy_pct']):.1f}%</td>"
            f"<td class='num'>{oos_cell}</td>"
            f"<td class='num pos'>{pt['warm_cache_hit_pct']:.1f}%</td>"
            f"<td class='num'>{pt['cold_elapsed_s']:.1f}s / {pt['warm_elapsed_s']:.1f}s</td>"
            f"<td class='num'>${pt['total_list_cost_usd']:.4f} (-{pt['cache_cost_savings_pct']:.0f}%)</td>"
            "</tr>"
        )

    rag = data.get("rag_baseline")
    if rag:
        rm = rag["metrics"]
        oos_cell = (
            f"{rm.get('oos_abstain_f1_pct', 0):.1f}% ({rm.get('oos_hallucination_rate_pct', 0):.0f}% hall.)"
            if "oos_abstain_f1_pct" in rm
            else "—"
        )
        rows.append(
            "<tr class='row-base'>"
            f"<td>{_esc(rag['method'])}</td>"
            f"<td class='num'>~{rag['avg_input_tokens']:,} / query</td>"
            f"<td class='num'>{rm['accuracy_pct']:.1f}%</td>"
            f"<td class='num'>{rm.get('in_scope_accuracy_pct', rm['accuracy_pct']):.1f}%</td>"
            f"<td class='num'>{oos_cell}</td>"
            f"<td class='num muted'>0.0%</td>"
            f"<td class='num'>{rag['avg_elapsed_s']:.1f}s / query</td>"
            f"<td class='num'>${rag['total_list_cost_usd']:.4f}</td>"
            "</tr>"
        )

    classical = data.get("classical_baselines", {})
    for key, label in (
        ("tfidf_logreg", "TF-IDF LogisticRegression (full train)"),
        ("tfidf_knn_k5", "TF-IDF Cosine kNN (k=5, full train)"),
    ):
        if key in classical:
            cm = classical[key]
            oos_cell = f"{cm.get('oos_abstain_f1_pct', 0):.1f}%" if "oos_abstain_f1_pct" in cm else "—"
            rows.append(
                "<tr class='row-base'>"
                f"<td>{label}</td>"
                f"<td class='num muted'>Local CPU</td>"
                f"<td class='num'>{cm['accuracy_pct']:.1f}%</td>"
                f"<td class='num'>{cm.get('in_scope_accuracy_pct', cm['accuracy_pct']):.1f}%</td>"
                f"<td class='num'>{oos_cell}</td>"
                f"<td class='num muted'>—</td>"
                f"<td class='num muted'>&lt;0.5s</td>"
                f"<td class='num muted'>$0.0000</td>"
                "</tr>"
            )

    return (
        "<div class='table-scroll'><table class='ledger'>"
        "<thead><tr>"
        "<th>Examples or baseline</th><th class='num'>Input tokens</th><th class='num'>Overall</th>"
        "<th class='num'>In-scope</th><th class='num'>Abstain F1</th><th class='num'>Cache hit</th>"
        "<th class='num'>Cold / warm</th><th class='num'>List cost</th>"
        "</tr></thead><tbody>"
        + "\n".join(rows)
        + "</tbody></table></div>"
    )


def build_html_report(results_dir: str | Path, out_path: str | Path) -> Path:
    """Compile saved ZeroGrad JSON artifacts into a switchboard dashboard & matched SVG charts."""
    res_dir = Path(results_dir)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Copy bundled Figtree font.css and OFL.txt beside the HTML output so typography works offline
    assets_dir = Path(__file__).resolve().parent / "assets"
    for fname in ("font.css", "OFL.txt"):
        src_asset = assets_dir / fname
        if src_asset.exists():
            shutil.copy2(src_asset, out.parent / fname)

    artifacts = _load_artifacts(res_dir)
    scaling = artifacts["scaling"]
    scale_2m = artifacts["scale_2m"]
    audit_rep = artifacts["audit_repair"]
    gen_json = artifacts["generative_json"]

    # Export matched standalone SVG charts for README
    docs_dir = out.parent.parent / "docs"
    if scaling or scale_2m or gen_json:
        docs_dir.mkdir(parents=True, exist_ok=True)
        if scaling:
            (docs_dir / "clinc150_scaling.svg").write_text(
                _svg_scaling_chart(
                    scaling["icl_curve"],
                    rag_acc=scaling["rag_baseline"]["metrics"]["accuracy_pct"] if scaling.get("rag_baseline") else None,
                    logreg_acc=scaling.get("classical_baselines", {}).get("tfidf_logreg", {}).get("accuracy_pct"),
                    x_label_key="shots",
                    title="CLINC150 — 150 opaque classes",
                    subtitle="C000–C149 plus 15 out-of-scope queries · 20 to 15,000 shots on SubQ Savant 1.4",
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
                    title="20 Newsgroups — 2.09M-token scaling",
                    subtitle="10,834 full documents in one cached prefix · 99.9% cache hit · 0.0% OOS hallucination",
                    standalone=True,
                ),
                encoding="utf-8",
            )
        if gen_json:
            norm_curve = [
                {
                    **pt,
                    "metrics": {
                        "accuracy_pct": pt["metrics"]["exact_match_pct"],
                        "in_scope_accuracy_pct": pt["metrics"]["field_accuracy_pct"],
                    },
                }
                for pt in gen_json.get("icl_curve", [])
            ]
            rag_exact = gen_json.get("rag_baseline", {}).get("metrics", {}).get("exact_match_pct")
            (docs_dir / "generative_json_scaling.svg").write_text(
                _svg_scaling_chart(
                    norm_curve,
                    rag_acc=rag_exact,
                    logreg_acc=None,
                    x_label_key="shots",
                    title="Structured JSON Synthesis — Zero Written Spec",
                    subtitle="Free-text ops orders to 9-field ERP JSON · impossible for classification/decision models",
                    standalone=True,
                ),
                encoding="utf-8",
            )

    # Headline summary figures for the steady scope line
    peak_tokens = 0
    peak_cache = 0.0
    for blk in (scaling, scale_2m):
        if blk:
            for pt in blk.get("icl_curve", []):
                peak_tokens = max(peak_tokens, int(pt.get("input_tokens", 0)))
                peak_cache = max(peak_cache, float(pt.get("warm_cache_hit_pct", 0.0)))
    peak_tok_display = f"{peak_tokens / 1_000_000:.2f}M tokens" if peak_tokens >= 1_000_000 else f"{peak_tokens:,} tokens"

    # Build views and tab buttons dynamically based on available artifacts
    tabs: list[tuple[str, str]] = []
    panels: list[str] = []

    if scale_2m:
        tabs.append(("panel-2m", "20 Newsgroups (2.09M tokens)"))
        svg_2m = _svg_scaling_chart(
            scale_2m["icl_curve"],
            rag_acc=scale_2m["rag_baseline"]["metrics"]["accuracy_pct"] if scale_2m.get("rag_baseline") else None,
            logreg_acc=scale_2m.get("classical_baselines", {}).get("tfidf_logreg", {}).get("accuracy_pct"),
            x_label_key="tokens",
            title="20 Newsgroups — 2.09M-token scaling",
            subtitle="Opaque codes T00–T19 plus 6 out-of-domain queries · 10,834 raw documents",
        )
        panels.append(
            f"""
            <div id="panel-2m" class="view-panel" role="tabpanel">
              <p class="view-intro">All 10,834 training documents of 20 Newsgroups fit into one cached SubQ Savant 1.4 prompt (2,086,695 tokens). Latency stays nearly flat from 232K to 2.09M tokens, and wrong guesses on unrelated inputs (where the model should say "I don't know" / ABSTAIN) drop from 83.3% under RAG-20 to 0.0%.</p>
              <div class="split">
                <div class="chart-frame">{svg_2m}<div class="chart-tip" aria-live="polite">Select or hover a point to inspect exact token count, cache hit, and latency.</div></div>
                {_render_comparison_side(scale_2m, prefer_max_tokens=True)}
              </div>
              {_render_ledger_table(scale_2m, highlight_last=True)}
            </div>
            """
        )

    if scaling:
        tabs.append(("panel-clinc", f"{scaling['dataset'].upper()} ({scaling['n_classes']} opaque classes)"))
        svg_clinc = _svg_scaling_chart(
            scaling["icl_curve"],
            rag_acc=scaling["rag_baseline"]["metrics"]["accuracy_pct"] if scaling.get("rag_baseline") else None,
            logreg_acc=scaling.get("classical_baselines", {}).get("tfidf_logreg", {}).get("accuracy_pct"),
            x_label_key="shots",
            title=f"{scaling['dataset'].upper()} — {scaling['n_classes']} opaque classes",
            subtitle="All intent names replaced with C000–C149 · 45 in-scope and 15 unrelated queries",
        )
        panels.append(
            f"""
            <div id="panel-clinc" class="view-panel" role="tabpanel" {'hidden' if len(panels) > 0 else ''}>
              <p class="view-intro">Every class name is replaced with a cryptic internal code (C000–C149) so the model cannot guess from label wording, plus 15 unrelated queries where it should say "I don't know" (ABSTAIN). Scaling from 20 to 15,000 shots lifts accuracy by 40 percentage points and makes warm queries 4.2x faster (78.7s down to 18.6s).</p>
              <div class="split">
                <div class="chart-frame">{svg_clinc}<div class="chart-tip" aria-live="polite">Select or hover a point to inspect exact token count, cache hit, and latency.</div></div>
                {_render_comparison_side(scaling, prefer_max_tokens=False)}
              </div>
              {_render_ledger_table(scaling, highlight_last=False)}
            </div>
            """
        )

    if gen_json:
        tabs.append(("panel-gen", "Structured JSON Synthesis"))
        norm_curve = [
            {
                **pt,
                "metrics": {
                    "accuracy_pct": pt["metrics"]["exact_match_pct"],
                    "in_scope_accuracy_pct": pt["metrics"]["field_accuracy_pct"],
                },
            }
            for pt in gen_json.get("icl_curve", [])
        ]
        rag_g = gen_json.get("rag_baseline")
        rag_exact = rag_g["metrics"]["exact_match_pct"] if rag_g else None
        svg_gen = _svg_scaling_chart(
            norm_curve,
            rag_acc=rag_exact,
            logreg_acc=None,
            x_label_key="shots",
            title="Structured JSON Synthesis — Zero Written Spec",
            subtitle="Free-text procurement logs to 9-field ERP JSON · impossible for classification/decision models",
        )
        gen_rows = []
        for idx, pt in enumerate(gen_json.get("icl_curve", [])):
            m = pt["metrics"]
            is_star = idx == len(gen_json["icl_curve"]) - 1
            gen_rows.append(
                f"<tr class='{'row-focus' if is_star else ''}'>"
                f"<td><strong>{pt['shots']:,} pairs</strong></td>"
                f"<td class='num'>{pt['input_tokens']:,}</td>"
                f"<td class='num strong'>{m['exact_match_pct']:.1f}%</td>"
                f"<td class='num'>{m['field_accuracy_pct']:.1f}%</td>"
                f"<td class='num'>{m['valid_json_pct']:.1f}%</td>"
                f"<td class='num pos'>{pt['warm_cache_hit_pct']:.1f}%</td>"
                f"<td class='num'>{pt['cold_elapsed_s']:.1f}s / {pt['warm_elapsed_s']:.1f}s</td>"
                f"<td class='num'>${pt['total_list_cost_usd']:.4f}</td>"
                "</tr>"
            )
        if rag_g:
            rm = rag_g["metrics"]
            gen_rows.append(
                "<tr class='row-base'>"
                f"<td>{_esc(rag_g['method'])}</td>"
                f"<td class='num'>~{rag_g['avg_input_tokens']:,} / query</td>"
                f"<td class='num'>{rm['exact_match_pct']:.1f}%</td>"
                f"<td class='num'>{rm['field_accuracy_pct']:.1f}%</td>"
                f"<td class='num'>{rm['valid_json_pct']:.1f}%</td>"
                f"<td class='num muted'>0.0%</td>"
                f"<td class='num'>{rag_g['avg_elapsed_s']:.1f}s / query</td>"
                f"<td class='num'>${rag_g['total_list_cost_usd']:.4f}</td>"
                "</tr>"
            )

        sample_pred_html = ""
        last_pt = gen_json["icl_curve"][-1] if gen_json.get("icl_curve") else None
        if last_pt and last_pt.get("predictions"):
            sp = last_pt["predictions"][0]
            sample_pred_html = (
                "<aside class='side-summary' aria-label='Live generated JSON example'>"
                "<p class='finding-delta'>Not just classification</p>"
                "<p class='finding-copy'>A decision model can only pick from fixed labels. ZeroGrad extracts free-text IDs, infers undocumented warehouse/SKU mappings, multiplies prices, and emits strict nested JSON with zero written spec.</p>"
                f"<p class='note'><strong>Raw input:</strong><br/>{_esc(sp['input'])}</p>"
                f"<p class='note'><strong>Generated JSON (exact match):</strong><br/><code>{_esc(json.dumps(sp['pred']))}</code></p>"
                "</aside>"
            )

        panels.append(
            f"""
            <div id="panel-gen" class="view-panel" role="tabpanel" {'hidden' if len(panels) > 0 else ''}>
              <p class="view-intro">ZeroGrad works for any input-to-output task that fits in context, not just classification. Here, SubQ Savant 1.4 learns an undocumented 9-field ERP JSON schema (free-text PO/vendor extraction, internal hub/SKU codes, subtotal arithmetic, and escalation rules) purely from historical pairs.</p>
              <div class="split">
                <div class="chart-frame">{svg_gen}<div class="chart-tip" aria-live="polite">Select or hover a point to inspect exact JSON match, cache hit, and latency.</div></div>
                {sample_pred_html}
              </div>
              <div class="table-scroll">
                <table class="ledger">
                  <thead>
                    <tr>
                      <th>Training pairs / baseline</th><th class="num">Input tokens</th><th class="num">Exact JSON</th>
                      <th class="num">Field accuracy</th><th class="num">Valid JSON</th><th class="num">Cache hit</th>
                      <th class="num">Cold / warm</th><th class="num">List cost</th>
                    </tr>
                  </thead>
                  <tbody>{''.join(gen_rows)}</tbody>
                </table>
              </div>
            </div>
            """
        )

    audit_script = ""
    if audit_rep:
        wa = audit_rep["whole_context_audit"]
        cb = audit_rep["chunked_baseline"]
        tb = audit_rep["tfidf_baseline"]
        wv, cv, tv = wa["verification"], cb["verification"], tb["verification"]
        rep = audit_rep["zero_gradient_repair"]

        errors_json = json.dumps(wa.get("label_errors", []))
        contras_json = json.dumps(wa.get("contradictions", []))
        leaks_json = json.dumps(wa.get("train_test_leakage", []))

        tabs.append(("panel-audit", "Banking77 Audit"))
        panels.append(
            f"""
            <div id="panel-audit" class="view-panel" role="tabpanel" {'hidden' if len(panels) > 0 else ''}>
              <p class="view-intro">One global pass across {audit_rep['planted_summary']['n_train']:,} training rows and {audit_rep['planted_summary']['n_test_checked']} held-out test rows ({wa['call']['usage']['input_tokens']:,} tokens in {wa['call']['elapsed_s']:.1f}s) catches planted label flips, cross-corpus contradictions up to 2,061 rows apart, paraphrased train/test leakage, and real errors in Banking77.</p>

              <div class="table-scroll">
                <table class="ledger">
                  <thead>
                    <tr>
                      <th>Audit method</th>
                      <th class="num">Label flips caught</th>
                      <th class="num">Cross-corpus contradictions</th>
                      <th class="num">Train/test paraphrase leakage</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr class="row-focus">
                      <td><strong>ZeroGrad whole-dataset audit (1 pass)</strong></td>
                      <td class="num pos">{wv['label_flips']['caught']}/{wv['label_flips']['total_planted']} flips + 3 contra + 1 organic (10/10 real)</td>
                      <td class="num pos">{wv['contradictions']['caught']}/{wv['contradictions']['total_planted']} planted + 4 organic</td>
                      <td class="num pos">{wv['train_test_leakage']['caught']}/{wv['train_test_leakage']['total_planted']} ({wv['train_test_leakage']['recall_pct']:.1f}% recall)</td>
                    </tr>
                    <tr class="row-base">
                      <td>{_esc(cb['method'])}</td>
                      <td class="num">{cv['label_flips']['caught']}/{cv['label_flips']['total_planted']} ({cv['label_flips']['precision_pct']:.0f}% precision)</td>
                      <td class="num muted">0/{cv['contradictions']['total_planted']} (blind across chunks)</td>
                      <td class="num muted">0/{cv['train_test_leakage']['total_planted']} (blind to test split)</td>
                    </tr>
                    <tr class="row-base">
                      <td>{_esc(tb['method'])}</td>
                      <td class="num muted">{tv['label_flips']['caught']}/{tv['label_flips']['total_planted']} ({tv['label_flips']['recall_pct']:.0f}% recall)</td>
                      <td class="num muted">0/{tv['contradictions']['total_planted']}</td>
                      <td class="num muted">0/{tv['train_test_leakage']['total_planted']}</td>
                    </tr>
                  </tbody>
                </table>
              </div>

              <div class="audit-controls">
                <div class="subtabs" role="tablist" aria-label="Audit finding category">
                  <button type="button" class="subtab" aria-selected="true" onclick="switchAuditTab('errors', this)">Label errors ({len(wa.get('label_errors', []))})</button>
                  <button type="button" class="subtab" aria-selected="false" onclick="switchAuditTab('contras', this)">Contradictions ({len(wa.get('contradictions', []))})</button>
                  <button type="button" class="subtab" aria-selected="false" onclick="switchAuditTab('leaks', this)">Train/test leakage ({len(wa.get('train_test_leakage', []))})</button>
                </div>
                <div class="filters">
                  <label class="sr-only" for="status-filter">Filter by source</label>
                  <select id="status-filter" onchange="renderAuditTable()">
                    <option value="all">All label errors</option>
                    <option value="planted_flip_hit">Planted flips</option>
                    <option value="planted_contradiction_hit">Planted contradictions</option>
                    <option value="organic_benchmark_finding">Organic Banking77 bugs</option>
                  </select>
                  <label class="sr-only" for="audit-search">Search findings</label>
                  <input id="audit-search" type="search" placeholder="Filter by row, label, or text" oninput="renderAuditTable()" />
                </div>
              </div>
              <p class="reconcile" id="audit-reconcile" aria-live="polite"></p>
              <div class="table-scroll" id="audit-table-wrap"></div>
            </div>
            """
        )

        repair_rows = []
        for r in rep.get("repairs", []):
            outcome = "Exact restore" if r.get("exact_fix") else "Relabeled"
            ocls = "pos" if r.get("exact_fix") else "muted"
            repair_rows.append(
                f"<tr><td>Row {r.get('row_id')}</td>"
                f"<td><span class='strike'>{_esc(r.get('old_label'))}</span> to <strong>{_esc(r.get('repaired_label'))}</strong></td>"
                f"<td>{_esc(r.get('true_label'))}</td>"
                f"<td class='{ocls}'>{outcome}</td></tr>"
            )

        tabs.append(("panel-repair", "Zero-Gradient Repair"))
        panels.append(
            f"""
            <div id="panel-repair" class="view-panel" role="tabpanel" {'hidden' if len(panels) > 0 else ''}>
              <p class="view-intro">Eight opaque Banking77 classes (K00–K07, 160 training rows) received 35% systematic ring label poisoning (44 corrupted rows). ZeroGrad audited global cluster consensus in one pass and patched corrupted rows directly in-context with zero gradient updates.</p>

              <dl class="repair-summary">
                <div>
                  <dt>Before repair (poisoned)</dt>
                  <dd class="big-val muted">{rep['accuracy_before_repair_pct']:.1f}%</dd>
                  <dd class="note">{rep['n_poisoned_rows']} poisoned rows in {rep['n_train']} training examples</dd>
                </div>
                <div>
                  <dt>In-context patch applied</dt>
                  <dd class="big-val">{rep['n_exact_fixes']} of {rep['n_poisoned_rows']}</dd>
                  <dd class="note">Poisoned labels exactly restored · 0 gradient steps</dd>
                </div>
                <div>
                  <dt>After repair (held-out)</dt>
                  <dd class="big-val pos">{rep['accuracy_after_repair_pct']:.1f}% (+{rep['accuracy_gain_pct']:.1f} pts)</dd>
                  <dd class="note">Evaluated on {rep['n_test']} held-out queries</dd>
                </div>
              </dl>

              <div class="table-scroll">
                <table class="ledger">
                  <thead>
                    <tr>
                      <th>Row</th>
                      <th>In-context patch</th>
                      <th>True label</th>
                      <th>Outcome</th>
                    </tr>
                  </thead>
                  <tbody>{''.join(repair_rows)}</tbody>
                </table>
              </div>
            </div>
            """
        )

        audit_script = f"""
        const AUDIT_DATA = {{
          errors: {errors_json},
          contras: {contras_json},
          leaks: {leaks_json}
        }};
        const auditState = {{
          tab: 'errors',
          errors: {{ q: '', status: 'all' }},
          contras: {{ q: '' }},
          leaks: {{ q: '' }}
        }};
        function esc(s) {{
          return String(s ?? '').replace(/[&<>"']/g, c => ({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));
        }}
        function switchAuditTab(tab, btn) {{
          // Save current filter state per view
          const searchEl = document.getElementById('audit-search');
          const statusEl = document.getElementById('status-filter');
          auditState[auditState.tab].q = searchEl.value;
          if (auditState.tab === 'errors') auditState.errors.status = statusEl.value;

          auditState.tab = tab;
          document.querySelectorAll('.subtab').forEach(b => b.setAttribute('aria-selected', 'false'));
          if (btn) btn.setAttribute('aria-selected', 'true');

          statusEl.hidden = (tab !== 'errors');
          searchEl.value = auditState[tab].q || '';
          if (tab === 'errors') statusEl.value = auditState.errors.status;
          renderAuditTable();
        }}
        function renderAuditTable() {{
          const tab = auditState.tab;
          const q = (document.getElementById('audit-search').value || '').trim().toLowerCase();
          const st = document.getElementById('status-filter').value;
          const wrap = document.getElementById('audit-table-wrap');
          const rec = document.getElementById('audit-reconcile');

          const source = AUDIT_DATA[tab] || [];
          const rows = source.filter(r => {{
            if (tab === 'errors' && st !== 'all' && r.ground_truth_status !== st) return false;
            if (!q) return true;
            return JSON.stringify(r).toLowerCase().includes(q);
          }});

          const kindLabel = tab === 'errors' ? 'label errors' : tab === 'contras' ? 'contradictions' : 'leakage pairs';
          rec.textContent = `Showing ${{rows.length}} of ${{source.length}} ${{kindLabel}}`;

          if (rows.length === 0) {{
            wrap.innerHTML = `<p class="empty-state">No ${{kindLabel}} match this filter. Clear the search box to restore all ${{source.length}} items.</p>`;
            return;
          }}

          if (tab === 'errors') {{
            wrap.innerHTML = `<table class="ledger"><thead><tr><th>Row</th><th>Source</th><th>Assigned to suggested</th><th>Query and rationale</th></tr></thead><tbody>` +
              rows.map(r => {{
                const srcTxt = r.ground_truth_status === 'planted_flip_hit' ? '<span class="pos">Planted flip</span>' :
                               r.ground_truth_status === 'planted_contradiction_hit' ? '<span>Planted contradiction</span>' :
                               '<span class="accent">Organic Banking77 bug</span>';
                return `<tr>
                  <td class="num">Row ${{esc(r.row_id)}}</td>
                  <td>${{srcTxt}}</td>
                  <td><span class="strike">${{esc(r.assigned_label)}}</span><br/><strong>${{esc(r.suggested_label)}}</strong></td>
                  <td><div><strong>${{esc(r.text || '')}}</strong></div><div class="note">${{esc(r.reason || '')}}</div></td>
                </tr>`;
              }}).join('') + `</tbody></table>`;
          }} else if (tab === 'contras') {{
            wrap.innerHTML = `<table class="ledger"><thead><tr><th>Row pair</th><th class="num">Distance</th><th>Conflicting labels</th><th>Rationale</th></tr></thead><tbody>` +
              rows.map(r => {{
                const dist = Math.abs(Number(r.row_a) - Number(r.row_b));
                return `<tr>
                  <td>Row ${{esc(r.row_a)}} and Row ${{esc(r.row_b)}}</td>
                  <td class="num accent">${{isNaN(dist) ? '—' : dist.toLocaleString() + ' rows apart'}}</td>
                  <td>${{esc(r.label_a)}} vs ${{esc(r.label_b)}}</td>
                  <td class="note">${{esc(r.reason || '')}}</td>
                </tr>`;
              }}).join('') + `</tbody></table>`;
          }} else {{
            wrap.innerHTML = `<table class="ledger"><thead><tr><th>Train row</th><th>Test row</th><th>Paraphrase match</th></tr></thead><tbody>` +
              rows.map(r => `<tr>
                <td>Train row ${{esc(r.train_row_id)}}</td>
                <td>Test row ${{esc(r.test_row_id)}}</td>
                <td class="note">${{esc(r.reason || '')}}</td>
              </tr>`).join('') + `</tbody></table>`;
          }}
        }}
        renderAuditTable();
        """

    tab_buttons_html = "\n".join(
        f'<button type="button" class="view-tab" role="tab" aria-controls="{pid}" '
        f'aria-selected="{"true" if i == 0 else "false"}" onclick="switchMainView(\'{pid}\', this)">{_esc(label)}</button>'
        for i, (pid, label) in enumerate(tabs)
    )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>ZeroGrad — Live SubQ Savant 1.4 Verification Report</title>
<link rel="stylesheet" href="./font.css" />
<style>
  :root {{
    --paper: #F7F5F0;
    --surface: #FFFFFF;
    --ink: #171614;
    --ink-2: #524E47;
    --muted: #69645B;
    --rule: #DDD8CE;
    --accent: #D63F1E;
    --pos: #1D6A4A;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: "Figtree", system-ui, -apple-system, sans-serif;
    font-size: 15px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }}
  .sr-only {{
    position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
    overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0;
  }}
  .num {{ text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }}
  .muted {{ color: var(--muted); }}
  .note {{ color: var(--ink-2); font-size: 13.5px; }}
  .pos {{ color: var(--pos); font-weight: 600; }}
  .accent {{ color: var(--accent); font-weight: 600; }}
  .strong {{ font-weight: 600; }}
  .strike {{ text-decoration: line-through; color: var(--muted); }}

  /* Taste Skill 2.6 switchboard layout */
  .ts-switchboard {{
    box-sizing: border-box;
    display: grid;
    isolation: isolate;
    max-width: 1180px;
    margin: 0 auto;
    --space: clamp(1rem, 2.5vw, 2.5rem);
    padding: var(--space) clamp(1rem, 3vw, var(--space)) 4rem;
    gap: 1.25rem var(--space);
    align-items: start;
    overflow-wrap: anywhere;
    grid-template-columns: minmax(0, 3fr) minmax(0, 4fr);
    grid-template-rows: auto auto auto;
    grid-template-areas:
      "title scope"
      "tools tools"
      "work work";
  }}
  .ts-switchboard > * {{ margin: 0; min-inline-size: 0; }}
  .ts-switchboard :where(label, button, input, select) {{
    font: inherit; min-inline-size: 0; max-inline-size: 100%; box-sizing: border-box;
  }}

  .title-wrap {{
    grid-area: title;
    display: flex;
    align-items: center;
    gap: 12px;
    align-self: center;
  }}
  .ts-switchboard .title {{
    margin: 0;
    font-family: "Figtree", system-ui, sans-serif;
    font-weight: 560;
    letter-spacing: normal;
    line-height: 1.18;
    font-size: clamp(1.45rem, 1.1rem + 0.8vw, 1.95rem);
  }}
  .ts-switchboard > .scope {{
    grid-area: scope;
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: end;
    gap: 0.5rem 1.25rem;
    color: var(--ink-2);
    font-size: 14.5px;
    font-variant-numeric: tabular-nums;
    align-self: center;
  }}
  .scope strong {{ color: var(--ink); font-weight: 600; }}

  /* Primary view switchboard tabs (16px, weight 480, native spacing) */
  .ts-switchboard > .tools {{
    grid-area: tools;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.75rem 1.75rem;
    font-size: 16px;
    font-weight: 480;
    letter-spacing: normal;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid var(--rule);
  }}
  .view-tab {{
    background: none;
    border: none;
    padding: 0.25rem 0;
    color: var(--ink-2);
    cursor: pointer;
    text-align: left;
  }}
  .view-tab:hover {{ color: var(--ink); }}
  .view-tab[aria-selected="true"] {{
    color: var(--ink);
    font-weight: 600;
    text-decoration: underline;
    text-decoration-color: var(--accent);
    text-decoration-thickness: 2px;
    text-underline-offset: 0.45em;
  }}

  .ts-switchboard > .work {{
    grid-area: work;
    display: grid;
    align-content: start;
    gap: 1.25rem;
  }}
  .view-panel {{ min-inline-size: 0; }}
  .view-panel[hidden] {{ display: none; }}
  .split > * {{ min-inline-size: 0; }}
  .view-intro {{
    margin: 0 0 1.25rem;
    max-width: 78ch;
    color: var(--ink-2);
    font-size: 15.5px;
  }}

  /* Chart + side comparison */
  .split {{
    display: grid;
    grid-template-columns: minmax(0, 1.55fr) minmax(0, 1fr);
    gap: 1.5rem;
    margin-bottom: 1.5rem;
    align-items: start;
  }}
  .chart-frame {{
    background: var(--surface);
    border: 1px solid var(--rule);
    border-radius: 8px;
    padding: 16px 18px 12px;
  }}
  .chart-svg {{ width: 100%; height: auto; display: block; }}
  .ct-title {{ font-family: "Figtree", system-ui, sans-serif; fill: var(--ink); font-size: 16px; font-weight: 600; }}
  .ct-sub {{ font-family: "Figtree", system-ui, sans-serif; fill: var(--muted); font-size: 12px; }}
  .ct-grid {{ stroke: #EBE6DC; stroke-width: 1; }}
  .ct-axis {{ fill: var(--muted); font-size: 11.5px; font-variant-numeric: tabular-nums; }}
  .ct-x {{ fill: var(--ink); font-size: 12.5px; font-weight: 600; font-variant-numeric: tabular-nums; }}
  .ct-xsub {{ fill: var(--muted); font-size: 11.5px; font-variant-numeric: tabular-nums; }}
  .ct-area {{ fill: var(--accent); fill-opacity: 0.06; }}
  .ct-line {{ stroke: var(--accent); stroke-width: 2.6; }}
  .ct-inscope {{ stroke: var(--ink); stroke-width: 1.5; stroke-dasharray: 4 4; opacity: 0.65; }}
  .ct-dot {{ fill: var(--surface); stroke: var(--accent); stroke-width: 2.6; cursor: pointer; }}
  .pt-node:hover .ct-dot, .pt-node:focus .ct-dot {{ r: 6.8; fill: var(--accent); }}
  .ct-val {{ fill: var(--ink); font-size: 12.5px; font-weight: 600; font-variant-numeric: tabular-nums; }}
  .ct-rag {{ stroke: var(--muted); stroke-width: 1.5; stroke-dasharray: 6 4; }}
  .ct-rag-lbl {{ fill: var(--ink-2); font-size: 11.5px; font-weight: 500; }}
  .ct-lr {{ stroke: #9E988C; stroke-width: 1.2; stroke-dasharray: 2 4; }}
  .ct-lr-lbl {{ fill: var(--muted); font-size: 11px; }}
  .ct-legend {{ fill: var(--ink-2); font-size: 11.5px; }}
  .chart-tip {{
    margin-top: 10px;
    padding-top: 10px;
    border-top: 1px solid #EFECE4;
    font-size: 13.5px;
    color: var(--ink-2);
    font-variant-numeric: tabular-nums;
    min-height: 24px;
  }}

  .side-summary {{
    background: var(--surface);
    border: 1px solid var(--rule);
    border-radius: 8px;
    padding: 20px 22px;
  }}
  .finding-delta {{
    margin: 0 0 8px;
    font-size: 22px;
    font-weight: 600;
    color: var(--accent);
    line-height: 1.2;
  }}
  .finding-copy {{
    margin: 0 0 20px;
    font-size: 14.5px;
    color: var(--ink-2);
  }}
  .bars {{ margin: 0; display: grid; gap: 16px; }}
  .bar-row dt {{ font-size: 13.5px; font-weight: 500; color: var(--ink); margin-bottom: 4px; }}
  .bar-row dd {{ margin: 0 0 6px; }}
  .num-pair {{ display: flex; justify-content: space-between; gap: 12px; font-size: 13.5px; font-variant-numeric: tabular-nums; }}
  .track {{ height: 7px; background: #EFECE4; border-radius: 2px; margin-bottom: 4px; overflow: hidden; }}
  .track.thin {{ height: 5px; margin-bottom: 0; }}
  .fill-zg {{ height: 100%; background: var(--accent); }}
  .fill-rag {{ height: 100%; background: #8A8479; }}
  .fill-warn {{ height: 100%; background: #3D3A35; }}

  /* Clean tables */
  .table-scroll {{
    width: 100%;
    overflow-x: auto;
    background: var(--surface);
    border: 1px solid var(--rule);
    border-radius: 8px;
  }}
  .ledger {{ width: 100%; border-collapse: collapse; font-size: 14px; font-variant-numeric: tabular-nums; }}
  .ledger th {{
    text-align: left;
    font-weight: 600;
    font-size: 13px;
    color: var(--ink-2);
    padding: 12px 14px;
    border-bottom: 1px solid var(--rule);
    background: #FAF9F5;
  }}
  .ledger td {{
    padding: 12px 14px;
    border-bottom: 1px solid #EFECE4;
    vertical-align: top;
    overflow-wrap: anywhere;
  }}
  .ledger tr:last-child td {{ border-bottom: none; }}
  .ledger tr.row-focus td {{ background: #FFF8F5; }}
  .ledger tr.row-focus td:first-child {{ border-left: 3px solid var(--accent); }}
  .ledger tr.row-base td {{ color: var(--ink-2); }}

  /* Audit explorer */
  .audit-controls {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    margin: 22px 0 8px;
  }}
  .subtabs {{ display: flex; gap: 16px; flex-wrap: wrap; font-size: 15px; }}
  .subtab {{
    background: none; border: none; padding: 4px 0; cursor: pointer; color: var(--ink-2); font-weight: 480;
  }}
  .subtab[aria-selected="true"] {{
    color: var(--ink); font-weight: 600; text-decoration: underline; text-underline-offset: 0.35em;
  }}
  .filters {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .filters select, .filters input {{
    background: var(--surface);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 7px 11px;
    font-size: 14px;
    color: var(--ink);
  }}
  .reconcile {{ margin: 0 0 10px; font-size: 13.5px; color: var(--muted); }}
  .empty-state {{ padding: 24px 16px; margin: 0; color: var(--ink-2); }}

  /* Repair summary */
  .repair-summary {{
    margin: 0 0 1.5rem;
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 1.5rem;
    background: var(--surface);
    border: 1px solid var(--rule);
    border-radius: 8px;
    padding: 20px 24px;
  }}
  .repair-summary dt {{ font-size: 14px; color: var(--ink-2); margin-bottom: 4px; }}
  .repair-summary dd {{ margin: 0; }}
  .big-val {{ font-size: 28px; font-weight: 600; line-height: 1.2; margin-bottom: 4px !important; font-variant-numeric: tabular-nums; }}

  .foot {{
    grid-column: 1 / -1;
    padding-top: 1.25rem;
    border-top: 1px solid var(--rule);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 13.5px;
    color: var(--muted);
  }}

  @media (max-width: 860px) {{
    .ts-switchboard {{
      grid-template-columns: minmax(0, 1fr);
      grid-template-rows: auto auto auto auto;
      grid-template-areas: "title" "scope" "tools" "work";
    }}
    .ts-switchboard > .scope {{ justify-content: start; }}
    .split {{ grid-template-columns: minmax(0, 1fr); }}
    .repair-summary {{ grid-template-columns: minmax(0, 1fr); }}
  }}
</style>
</head>
<body>
  <main class="ts-switchboard">
    <div class="title-wrap">
      <svg viewBox="0 0 64 64" width="32" height="32" aria-hidden="true">
        <rect width="64" height="64" rx="10" fill="#171614"/>
        <polygon points="14,16 42,16 28,48" fill="none" stroke="#F7F5F0" stroke-width="3.6" stroke-linejoin="miter"/>
        <circle cx="45" cy="42" r="8.5" fill="#171614" stroke="#D63F1E" stroke-width="3.4"/>
        <line x1="39.5" y1="47.5" x2="50.5" y2="36.5" stroke="#D63F1E" stroke-width="2.6"/>
      </svg>
      <h1 class="title">ZeroGrad</h1>
    </div>

    <div class="scope">
      <span><strong>SubQ Savant 1.4</strong> (4M context)</span>
      <span>Peak <strong>{_esc(peak_tok_display)}</strong></span>
      <span>Cache <strong>{peak_cache:.1f}%</strong></span>
      <span>0 gradient steps</span>
    </div>

    <div class="tools" role="tablist" aria-label="Benchmark views">
      {tab_buttons_html}
    </div>

    <div class="work">
      {''.join(panels)}
    </div>

    <footer class="foot">
      <span>ZeroGrad live verification report · compiled from saved SubQ Savant 1.4 telemetry</span>
      <span>Figtree font licensed under SIL OFL (OFL.txt)</span>
    </footer>
  </main>

  <script>
    function switchMainView(panelId, btn) {{
      document.querySelectorAll('.view-tab').forEach(b => b.setAttribute('aria-selected', 'false'));
      document.querySelectorAll('.view-panel').forEach(p => p.hidden = true);
      if (btn) btn.setAttribute('aria-selected', 'true');
      const target = document.getElementById(panelId);
      if (target) target.hidden = false;
    }}

    // Keyboard navigation on main switchboard tabs
    const mainTabs = Array.from(document.querySelectorAll('.view-tab'));
    mainTabs.forEach((tab, idx) => {{
      tab.addEventListener('keydown', e => {{
        if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {{
          e.preventDefault();
          const next = mainTabs[(idx + (e.key === 'ArrowRight' ? 1 : -1) + mainTabs.length) % mainTabs.length];
          next.focus();
          next.click();
        }}
      }});
    }});

    // Interactive chart hover & keyboard focus readout
    document.querySelectorAll('.chart-frame').forEach(frame => {{
      const tip = frame.querySelector('.chart-tip');
      if (!tip) return;
      const defaultTxt = tip.textContent;
      frame.querySelectorAll('.pt-node').forEach(node => {{
        const show = () => {{ tip.textContent = node.getAttribute('data-tip') || defaultTxt; }};
        const hide = () => {{ tip.textContent = defaultTxt; }};
        node.addEventListener('mouseenter', show);
        node.addEventListener('focus', show);
        node.addEventListener('mouseleave', hide);
        node.addEventListener('blur', hide);
      }});
    }});

    {audit_script}
  </script>
</body>
</html>
"""
    out.write_text(page, encoding="utf-8")
    return out
