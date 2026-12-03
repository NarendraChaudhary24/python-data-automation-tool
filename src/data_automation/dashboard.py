"""Standalone responsive HTML website dashboard generator for pipeline runs."""

from __future__ import annotations

import html
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data_automation.analytics import AnalyticsReport
from data_automation.cleaning import CleaningAudit
from data_automation.reporting import DatasetExportArtifacts
from data_automation.visualization import ChartArtifact


@dataclass
class DatasetDashboardInput:
    """All artifacts and metrics required to render a dataset inside the HTML dashboard."""

    dataset_name: str
    file_format: str
    source_path: str
    dataset_dir: Path
    report: AnalyticsReport
    audit: CleaningAudit
    charts: list[ChartArtifact]
    exports: DatasetExportArtifacts


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _fmt_num(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if abs(value) >= 1000:
            return f"{value:,.2f}"
        return f"{value:.4f}".rstrip("0").rstrip(".") if "." in f"{value:.4f}" else str(value)
    return _esc(value)


def _rel_href(target: Path, html_dir: Path) -> str:
    return Path(os.path.relpath(target, start=html_dir)).as_posix()


def _render_dataset_panel(
    item: DatasetDashboardInput,
    html_dir: Path,
    panel_idx: int,
    is_active: bool,
) -> str:
    audit = item.audit
    report = item.report
    active_cls = " active" if is_active else ""

    imputed_total = sum(audit.imputed_counts.values())
    outliers_total = sum(audit.outliers_detected.values())

    # Quick file download/view pills
    artifact_links: list[str] = []
    for fmt, fpath in item.exports.cleaned_files.items():
        href = _rel_href(fpath, html_dir)
        artifact_links.append(
            f'<a class="artifact-pill" href="{_esc(href)}" download>{_esc(fmt.upper())} Cleaned Data</a>'
        )
    if item.exports.metrics_json_path:
        artifact_links.append(
            f'<a class="artifact-pill" href="{_esc(_rel_href(item.exports.metrics_json_path, html_dir))}" target="_blank">metrics.json</a>'
        )
    if item.exports.markdown_report_path:
        artifact_links.append(
            f'<a class="artifact-pill" href="{_esc(_rel_href(item.exports.markdown_report_path, html_dir))}" target="_blank">summary_report.md</a>'
        )

    # Imputation table
    imputation_rows = ""
    if audit.imputed_counts:
        for col, cnt in audit.imputed_counts.items():
            before = audit.missing_before.get(col, cnt)
            strategy = audit.imputation_strategies_used.get(col, "-")
            imputation_rows += (
                f"<tr><td><code>{_esc(col)}</code></td>"
                f"<td class='num'>{before:,}</td>"
                f"<td class='num'>{cnt:,}</td>"
                f"<td><span class='badge badge-teal'>{_esc(strategy)}</span></td></tr>"
            )
    else:
        imputation_rows = "<tr><td colspan='4' class='empty-row'>No missing values detected.</td></tr>"

    # Outliers table
    outlier_rows = ""
    if audit.outliers_detected:
        for col, cnt in audit.outliers_detected.items():
            outlier_rows += (
                f"<tr><td><code>{_esc(col)}</code></td>"
                f"<td class='num'>{cnt:,}</td>"
                f"<td><span class='badge badge-amber'>{_esc(audit.outlier_action)} ({_esc(audit.outlier_method)})</span></td></tr>"
            )
    else:
        outlier_rows = "<tr><td colspan='3' class='empty-row'>No outliers exceeded threshold.</td></tr>"

    # Numeric stats table
    numeric_rows = ""
    if report.numeric_summary:
        for col, st in report.numeric_summary.items():
            numeric_rows += (
                f"<tr>"
                f"<td><code>{_esc(col)}</code></td>"
                f"<td class='num'>{_fmt_num(st.get('count'))}</td>"
                f"<td class='num'>{_fmt_num(st.get('mean'))}</td>"
                f"<td class='num'>{_fmt_num(st.get('std'))}</td>"
                f"<td class='num'>{_fmt_num(st.get('min'))}</td>"
                f"<td class='num'>{_fmt_num(st.get('median'))}</td>"
                f"<td class='num'>{_fmt_num(st.get('max'))}</td>"
                f"<td class='num'>{_fmt_num(st.get('iqr'))}</td>"
                f"<td class='num'>{_fmt_num(st.get('skewness'))}</td>"
                f"</tr>"
            )
    else:
        numeric_rows = "<tr><td colspan='9' class='empty-row'>No numeric features available.</td></tr>"

    # Categorical summary table
    cat_rows = ""
    if report.categorical_summary:
        for col, st in report.categorical_summary.items():
            top_list = st.get("top_categories", [])[:3]
            top_preview = ", ".join(f"{t['value']} ({t['pct']}%)" for t in top_list)
            cat_rows += (
                f"<tr>"
                f"<td><code>{_esc(col)}</code></td>"
                f"<td class='num'>{_fmt_num(st.get('count'))}</td>"
                f"<td class='num'>{_fmt_num(st.get('unique_count'))}</td>"
                f"<td><span class='badge badge-blue'>{_esc(st.get('top_value'))}</span></td>"
                f"<td class='num'>{_fmt_num(st.get('top_frequency'))}</td>"
                f"<td class='muted-cell'>{_esc(top_preview)}</td>"
                f"</tr>"
            )
    else:
        cat_rows = "<tr><td colspan='6' class='empty-row'>No categorical features available.</td></tr>"

    # Top correlations
    corr_html = ""
    if report.top_correlations:
        items_html = []
        for item_c in report.top_correlations[:6]:
            r = float(item_c["correlation"])
            width_pct = min(100, max(4, int(abs(r) * 100)))
            bar_cls = "corr-pos" if r >= 0 else "corr-neg"
            items_html.append(
                f"<div class='corr-row'>"
                f"<div class='corr-labels'><code>{_esc(item_c['feature_a'])}</code> × <code>{_esc(item_c['feature_b'])}</code></div>"
                f"<div class='corr-bar-wrap'><div class='corr-bar {bar_cls}' style='width:{width_pct}%'></div></div>"
                f"<div class='corr-val'>{r:+.3f}</div>"
                f"</div>"
            )
        corr_html = "<div class='corr-list'>" + "".join(items_html) + "</div>"
    else:
        corr_html = "<p class='empty-note'>Insufficient numeric variance for correlation pairs.</p>"

    # Time-series summary card
    ts_html = ""
    ts = report.time_series_trends
    if ts and ts.get("periods"):
        growth = ts.get("first_to_last_growth_pct")
        growth_badge = (
            f"<span class='badge {'badge-teal' if (growth or 0) >= 0 else 'badge-red'}'>{growth:+.2f}%</span>"
            if growth is not None
            else "<span class='badge'>N/A</span>"
        )
        ts_html = (
            f"<div class='ts-meta'>"
            f"<div><span>Date Column</span><strong><code>{_esc(ts.get('date_column'))}</code></strong></div>"
            f"<div><span>Frequency</span><strong>{_esc(ts.get('frequency'))} ({ts.get('period_count')} periods)</strong></div>"
            f"<div><span>Primary Metric</span><strong><code>{_esc(ts.get('primary_metric'))}</code></strong></div>"
            f"<div><span>First-to-Last Change</span>{growth_badge}</div>"
            f"</div>"
        )
    else:
        ts_html = "<p class='empty-note'>No datetime column detected for time-series resampling.</p>"

    # Exploratory charts gallery
    charts_cards = ""
    for chart in item.charts:
        src = _rel_href(chart.path, html_dir)
        charts_cards += (
            f"<article class='chart-card'>"
            f"<div class='chart-head'><h4>{_esc(chart.title)}</h4><p>{_esc(chart.description)}</p></div>"
            f"<button type='button' class='chart-img-btn' onclick=\"openLightbox('{_esc(src)}', '{_esc(chart.title)}')\">"
            f"<img src='{_esc(src)}' alt='{_esc(chart.title)}' loading='lazy' />"
            f"</button>"
            f"</article>"
        )
    if not charts_cards:
        charts_cards = "<p class='empty-note'>Visualizations disabled or no charts generated.</p>"

    return f"""
    <section class="dataset-panel{active_cls}" id="panel-{panel_idx}">
      <div class="panel-header">
        <div>
          <div class="eyebrow">DATASET PROFILE &bull; {_esc(item.file_format.upper())}</div>
          <h2>{_esc(item.dataset_name)}</h2>
          <p class="source-path">Source: <code>{_esc(item.source_path)}</code></p>
        </div>
        <div class="artifact-bar">
          {''.join(artifact_links)}
        </div>
      </div>

      <div class="kpi-grid">
        <div class="kpi-card">
          <span class="kpi-label">Rows (Before &rarr; After)</span>
          <strong class="kpi-value">{audit.rows_before:,} &rarr; {audit.rows_after:,}</strong>
          <span class="kpi-sub">{audit.duplicates_removed:,} duplicates removed</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">Missing Cells Imputed</span>
          <strong class="kpi-value">{imputed_total:,}</strong>
          <span class="kpi-sub">{report.overview.get('total_missing_cells', 0)} remaining nulls</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">Outliers Handled</span>
          <strong class="kpi-value">{outliers_total:,}</strong>
          <span class="kpi-sub">Policy: {_esc(audit.outlier_method)} / {_esc(audit.outlier_action)}</span>
        </div>
        <div class="kpi-card">
          <span class="kpi-label">Features &amp; Charts</span>
          <strong class="kpi-value">{audit.columns_after} cols &bull; {len(item.charts)} charts</strong>
          <span class="kpi-sub">{report.overview.get('numeric_column_count', 0)} numeric / {report.overview.get('categorical_column_count', 0)} categorical</span>
        </div>
      </div>

      <div class="two-col">
        <div class="card">
          <h3>Missing Data Imputation Audit</h3>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Column</th><th class="num">Missing Before</th><th class="num">Imputed</th><th>Strategy</th></tr></thead>
              <tbody>{imputation_rows}</tbody>
            </table>
          </div>
        </div>
        <div class="card">
          <h3>Outlier Detection &amp; Handling</h3>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Column</th><th class="num">Outliers Detected</th><th>Action</th></tr></thead>
              <tbody>{outlier_rows}</tbody>
            </table>
          </div>
        </div>
      </div>

      <div class="card">
        <h3>Numeric Statistical Metrics (Pandas &amp; NumPy)</h3>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Feature</th><th class="num">Count</th><th class="num">Mean</th>
                <th class="num">Std</th><th class="num">Min</th><th class="num">Median</th>
                <th class="num">Max</th><th class="num">IQR</th><th class="num">Skewness</th>
              </tr>
            </thead>
            <tbody>{numeric_rows}</tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h3>Categorical Breakdown</h3>
        <div class="table-wrap">
          <table>
            <thead>
              <tr><th>Feature</th><th class="num">Non-Null</th><th class="num">Unique</th><th>Top Value</th><th class="num">Top Freq</th><th>Top Categories</th></tr>
            </thead>
            <tbody>{cat_rows}</tbody>
          </table>
        </div>
      </div>

      <div class="two-col">
        <div class="card">
          <h3>Top Feature Correlations (Pearson r)</h3>
          {corr_html}
        </div>
        <div class="card">
          <h3>Time-Series Trend Summary</h3>
          {ts_html}
        </div>
      </div>

      <div class="card">
        <h3>Exploratory Visual Charts <span class="hint">(click any chart to zoom)</span></h3>
        <div class="chart-grid">
          {charts_cards}
        </div>
      </div>
    </section>
    """


def _render_shell_html(
    title: str,
    pipeline_name: str,
    run_id: str,
    finished_at: str,
    duration_seconds: float,
    items: list[DatasetDashboardInput],
    html_dir: Path,
) -> str:
    tabs_html = ""
    if len(items) > 1:
        tab_buttons = []
        for idx, item in enumerate(items):
            active_cls = " active" if idx == 0 else ""
            tab_buttons.append(
                f"<button type='button' class='tab-btn{active_cls}' data-panel='panel-{idx}' onclick='switchDataset(\"panel-{idx}\", this)'>"
                f"<span>{_esc(item.dataset_name)}</span>"
                f"<small>{_esc(item.file_format.upper())} &bull; {item.audit.rows_after:,} rows</small>"
                f"</button>"
            )
        tabs_html = "<nav class='dataset-tabs' aria-label='Dataset selector'>" + "".join(tab_buttons) + "</nav>"

    panels_html = "".join(
        _render_dataset_panel(item, html_dir=html_dir, panel_idx=idx, is_active=(idx == 0))
        for idx, item in enumerate(items)
    )

    total_rows = sum(i.audit.rows_after for i in items)
    total_imputed = sum(sum(i.audit.imputed_counts.values()) for i in items)
    total_outliers = sum(sum(i.audit.outliers_detected.values()) for i in items)
    total_charts = sum(len(i.charts) for i in items)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{_esc(title)}</title>
  <style>
    :root {{
      --bg: #fff1f5;
      --surface: #ffffff;
      --surface-2: #ffe4ec;
      --border: #fbcfe8;
      --text: #3b0a24;
      --muted: #834361;
      --cyan: #db2777;
      --teal: #0f766e;
      --amber: #b45309;
      --red: #be123c;
      --blue: #9d174d;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, "Segoe UI", Roboto, system-ui, -apple-system, sans-serif;
      background: radial-gradient(circle at top right, #ffd6e7 0%, var(--bg) 55%);
      color: var(--text);
      line-height: 1.5;
    }}
    code {{
      font-family: "Cascadia Code", Consolas, monospace;
      font-size: 0.88em;
      color: #be185d;
      background: rgba(236, 72, 153, 0.10);
      padding: 0.12rem 0.35rem;
      border-radius: 4px;
    }}
    .container {{
      max-width: 1320px;
      margin: 0 auto;
      padding: 2rem 1.25rem 3rem;
    }}
    .hero {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 1.25rem;
      padding: 1.75rem;
      border-radius: 16px;
      background: linear-gradient(135deg, #ffe4ef, #fff7fa);
      border: 1px solid #f9a8d4;
      box-shadow: 0 14px 36px rgba(219, 39, 119, 0.10);
      margin-bottom: 1.5rem;
    }}
    .hero-tag {{
      font-family: "Cascadia Code", Consolas, monospace;
      color: var(--cyan);
      font-size: 0.82rem;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      margin-bottom: 0.35rem;
    }}
    .hero h1 {{
      margin: 0;
      font-size: clamp(1.5rem, 2.5vw, 2.1rem);
      font-weight: 700;
      color: #500724;
    }}
    .hero-sub {{
      margin: 0.35rem 0 0;
      color: var(--muted);
      font-size: 0.95rem;
    }}
    .run-meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.75rem;
    }}
    .meta-pill {{
      background: rgba(236, 72, 153, 0.08);
      border: 1px solid rgba(236, 72, 153, 0.28);
      padding: 0.45rem 0.8rem;
      border-radius: 10px;
      font-size: 0.84rem;
    }}
    .meta-pill span {{
      color: var(--muted);
      display: block;
      font-size: 0.72rem;
      text-transform: uppercase;
    }}
    .global-strip {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 0.85rem;
      margin-bottom: 1.5rem;
    }}
    .strip-item {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 0.9rem 1.05rem;
      box-shadow: 0 4px 14px rgba(219, 39, 119, 0.05);
    }}
    .strip-item span {{
      display: block;
      color: var(--muted);
      font-size: 0.78rem;
    }}
    .strip-item strong {{
      font-size: 1.25rem;
      color: #500724;
    }}
    .dataset-tabs {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.65rem;
      margin-bottom: 1.25rem;
    }}
    .tab-btn {{
      cursor: pointer;
      border: 1px solid var(--border);
      background: var(--surface);
      color: var(--text);
      padding: 0.7rem 1.05rem;
      border-radius: 12px;
      text-align: left;
      transition: border-color 0.15s, background 0.15s, transform 0.1s;
    }}
    .tab-btn span {{
      display: block;
      font-weight: 600;
      font-size: 0.95rem;
    }}
    .tab-btn small {{
      color: var(--muted);
      font-size: 0.78rem;
    }}
    .tab-btn:hover {{
      border-color: var(--cyan);
      transform: translateY(-1px);
    }}
    .tab-btn.active {{
      background: linear-gradient(135deg, #fce7f3, #fbcfe8);
      border-color: var(--cyan);
      box-shadow: 0 4px 12px rgba(219, 39, 119, 0.14);
    }}
    .dataset-panel {{
      display: none;
    }}
    .dataset-panel.active {{
      display: block;
    }}
    .panel-header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 1rem;
      margin-bottom: 1.1rem;
    }}
    .eyebrow {{
      font-family: "Cascadia Code", Consolas, monospace;
      color: var(--cyan);
      font-size: 0.78rem;
      letter-spacing: 0.06em;
    }}
    .panel-header h2 {{
      margin: 0.15rem 0 0.2rem;
      font-size: 1.45rem;
      color: #500724;
    }}
    .source-path {{
      margin: 0;
      font-size: 0.84rem;
      color: var(--muted);
      word-break: break-all;
    }}
    .artifact-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
    }}
    .artifact-pill {{
      text-decoration: none;
      color: #831843;
      background: #fff0f6;
      border: 1px solid #f9a8d4;
      padding: 0.42rem 0.75rem;
      border-radius: 999px;
      font-size: 0.8rem;
      font-weight: 500;
    }}
    .artifact-pill:hover {{
      border-color: var(--cyan);
      background: #fce7f3;
      color: #500724;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 0.9rem;
      margin-bottom: 1.15rem;
    }}
    .kpi-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1rem 1.15rem;
      box-shadow: 0 4px 14px rgba(219, 39, 119, 0.05);
    }}
    .kpi-label {{
      display: block;
      font-size: 0.8rem;
      color: var(--muted);
    }}
    .kpi-value {{
      display: block;
      margin: 0.25rem 0;
      font-size: 1.28rem;
      color: #500724;
    }}
    .kpi-sub {{
      font-size: 0.8rem;
      color: var(--cyan);
    }}
    .two-col {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
      gap: 1rem;
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.15rem 1.25rem;
      margin-bottom: 1rem;
      box-shadow: 0 4px 16px rgba(219, 39, 119, 0.05);
    }}
    .card h3 {{
      margin: 0 0 0.85rem;
      font-size: 1.05rem;
      font-weight: 600;
      color: #500724;
    }}
    .hint {{
      color: var(--muted);
      font-size: 0.82rem;
      font-weight: 400;
    }}
    .table-wrap {{
      overflow-x: auto;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.88rem;
    }}
    th, td {{
      padding: 0.55rem 0.65rem;
      border-bottom: 1px solid rgba(244, 114, 182, 0.25);
      text-align: left;
      white-space: nowrap;
    }}
    th {{
      color: var(--muted);
      font-weight: 600;
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    th.num, td.num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
    }}
    .muted-cell {{
      color: var(--muted);
      white-space: normal;
      min-width: 220px;
    }}
    .empty-row, .empty-note {{
      color: var(--muted);
      font-style: italic;
    }}
    .badge {{
      display: inline-block;
      padding: 0.16rem 0.55rem;
      border-radius: 999px;
      font-size: 0.76rem;
      font-weight: 600;
      background: #fce7f3;
      color: #831843;
    }}
    .badge-teal {{ background: #d1fae5; color: #065f46; }}
    .badge-amber {{ background: #fef3c7; color: #92400e; }}
    .badge-blue {{ background: #fce7f3; color: #9d174d; }}
    .badge-red {{ background: #ffe4e6; color: #9f1239; }}
    .corr-list {{
      display: flex;
      flex-direction: column;
      gap: 0.65rem;
    }}
    .corr-row {{
      display: grid;
      grid-template-columns: minmax(180px, 1.3fr) 1fr 64px;
      align-items: center;
      gap: 0.75rem;
      font-size: 0.85rem;
    }}
    .corr-bar-wrap {{
      height: 9px;
      background: var(--surface-2);
      border-radius: 999px;
      overflow: hidden;
    }}
    .corr-bar {{
      height: 100%;
      border-radius: 999px;
    }}
    .corr-pos {{ background: linear-gradient(90deg, #f472b6, #db2777); }}
    .corr-neg {{ background: linear-gradient(90deg, #fb7185, #be123c); }}
    .corr-val {{
      text-align: right;
      font-family: "Cascadia Code", Consolas, monospace;
      font-weight: 600;
    }}
    .ts-meta {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 0.85rem;
    }}
    .ts-meta span {{
      display: block;
      font-size: 0.78rem;
      color: var(--muted);
    }}
    .chart-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 1rem;
    }}
    .chart-card {{
      background: #fff7fa;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 0.9rem;
      display: flex;
      flex-direction: column;
      gap: 0.65rem;
    }}
    .chart-head h4 {{
      margin: 0;
      font-size: 0.98rem;
      color: #500724;
    }}
    .chart-head p {{
      margin: 0.2rem 0 0;
      color: var(--muted);
      font-size: 0.82rem;
    }}
    .chart-img-btn {{
      padding: 0;
      border: 1px solid #fbcfe8;
      background: #ffffff;
      border-radius: 8px;
      overflow: hidden;
      cursor: zoom-in;
    }}
    .chart-img-btn img {{
      display: block;
      width: 100%;
      height: auto;
    }}
    .lightbox {{
      position: fixed;
      inset: 0;
      background: rgba(59, 10, 36, 0.72);
      display: none;
      align-items: center;
      justify-content: center;
      padding: 1.5rem;
      z-index: 999;
    }}
    .lightbox.open {{
      display: flex;
    }}
    .lightbox-inner {{
      max-width: 1100px;
      width: 100%;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1rem;
    }}
    .lightbox-top {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 0.75rem;
    }}
    .lightbox-close {{
      cursor: pointer;
      background: var(--surface-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 0.35rem 0.75rem;
      font-size: 0.88rem;
    }}
    .lightbox-inner img {{
      width: 100%;
      height: auto;
      background: #ffffff;
      border-radius: 8px;
    }}
    @media (max-width: 640px) {{
      .two-col, .chart-grid {{ grid-template-columns: 1fr; }}
      .corr-row {{ grid-template-columns: 1fr; gap: 0.35rem; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <header class="hero">
      <div>
        <div class="hero-tag">Data Engineering &amp; Analytics &bull; Automated Website Report</div>
        <h1>{_esc(pipeline_name)}</h1>
        <p class="hero-sub">Automated raw dataset ingestion, missing data imputation, statistical metrics, and exploratory charts.</p>
      </div>
      <div class="run-meta">
        <div class="meta-pill"><span>Run ID</span><strong><code>{_esc(run_id)}</code></strong></div>
        <div class="meta-pill"><span>Duration</span><strong>{duration_seconds:.3f}s</strong></div>
        <div class="meta-pill"><span>Completed (UTC)</span><strong>{_esc(finished_at[:19].replace('T', ' '))}</strong></div>
      </div>
    </header>

    <section class="global-strip">
      <div class="strip-item"><span>Datasets Processed</span><strong>{len(items)}</strong></div>
      <div class="strip-item"><span>Total Cleaned Rows</span><strong>{total_rows:,}</strong></div>
      <div class="strip-item"><span>Cells Imputed</span><strong>{total_imputed:,}</strong></div>
      <div class="strip-item"><span>Outliers Handled</span><strong>{total_outliers:,}</strong></div>
      <div class="strip-item"><span>Charts Generated</span><strong>{total_charts}</strong></div>
    </section>

    {tabs_html}
    {panels_html}
  </div>

  <div class="lightbox" id="lightbox" onclick="closeLightbox(event)">
    <div class="lightbox-inner">
      <div class="lightbox-top">
        <strong id="lightbox-title"></strong>
        <button type="button" class="lightbox-close" onclick="closeLightbox()">Close (Esc)</button>
      </div>
      <img id="lightbox-img" src="" alt="" />
    </div>
  </div>

  <script>
    function switchDataset(panelId, btn) {{
      document.querySelectorAll('.dataset-panel').forEach(p => p.classList.remove('active'));
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      const target = document.getElementById(panelId);
      if (target) target.classList.add('active');
      if (btn) btn.classList.add('active');
    }}
    function openLightbox(src, title) {{
      const lb = document.getElementById('lightbox');
      document.getElementById('lightbox-img').src = src;
      document.getElementById('lightbox-title').textContent = title;
      lb.classList.add('open');
    }}
    function closeLightbox(event) {{
      if (!event || event.target.id === 'lightbox') {{
        document.getElementById('lightbox').classList.remove('open');
      }}
    }}
    document.addEventListener('keydown', (e) => {{
      if (e.key === 'Escape') closeLightbox();
    }});
  </script>
</body>
</html>
"""


def write_run_dashboard(
    pipeline_name: str,
    run_id: str,
    finished_at: str,
    duration_seconds: float,
    items: list[DatasetDashboardInput],
    run_dir: Path,
    output_root: Path,
) -> tuple[Path, Path, dict[str, Path]]:
    """Write per-dataset HTML pages, run-level index.html, and latest output_root/index.html."""
    per_dataset_paths: dict[str, Path] = {}
    for item in items:
        ds_html_path = item.dataset_dir / "dashboard.html"
        ds_html = _render_shell_html(
            title=f"{item.dataset_name} | {pipeline_name}",
            pipeline_name=pipeline_name,
            run_id=run_id,
            finished_at=finished_at,
            duration_seconds=duration_seconds,
            items=[item],
            html_dir=item.dataset_dir,
        )
        ds_html_path.write_text(ds_html, encoding="utf-8")
        per_dataset_paths[item.dataset_name] = ds_html_path

    run_index_path = run_dir / "index.html"
    run_index_html = _render_shell_html(
        title=f"{pipeline_name} ({run_id})",
        pipeline_name=pipeline_name,
        run_id=run_id,
        finished_at=finished_at,
        duration_seconds=duration_seconds,
        items=items,
        html_dir=run_dir,
    )
    run_index_path.write_text(run_index_html, encoding="utf-8")

    latest_index_path = output_root / "index.html"
    latest_index_html = _render_shell_html(
        title=f"{pipeline_name} - Latest Report",
        pipeline_name=pipeline_name,
        run_id=run_id,
        finished_at=finished_at,
        duration_seconds=duration_seconds,
        items=items,
        html_dir=output_root,
    )
    latest_index_path.write_text(latest_index_html, encoding="utf-8")

    return run_index_path, latest_index_path, per_dataset_paths
