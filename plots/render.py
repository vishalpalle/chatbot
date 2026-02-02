#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go

from jinja2 import Environment, FileSystemLoader
import yaml
from plot_style import apply_bar_style, COLORS

BASE_DIR = Path("/mnt/models/central_llm/plots")
EEZ_MAP_PATH = BASE_DIR / "data" / "eez_country_map.json"

if not EEZ_MAP_PATH.exists():
    raise FileNotFoundError(f"Missing EEZ map: {EEZ_MAP_PATH}")

with open(EEZ_MAP_PATH, "r", encoding="utf-8") as f:
    EEZ_COUNTRY_MAP = json.load(f)



OUTPUT_DIR = BASE_DIR / "output"
TEMPLATE_DIR = BASE_DIR / "templates"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

env = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)))
template = env.get_template("base.html")


def load_data(path: Path) -> pd.DataFrame:
    with open(path, "r", encoding="utf-8") as f:
        return pd.DataFrame(json.load(f)["rows"])


# ---------- BAR ----------
def render_bar(df, x, title):
    counts = df[x].value_counts().reset_index()
    counts.columns = [x, "count"]

    fig = go.Figure()
    fig.add_bar(
        x=counts[x],
        y=counts["count"],
        text=counts["count"],
        customdata=counts[x],
        marker=dict(color=COLORS[:len(counts)])
    )

    apply_bar_style(fig, title)
    fig.update_layout(clickmode="event+select")
    return fig


# ---------- LINE ----------
def render_line(df, x, title):
    df = df.copy()
    df[x] = pd.to_datetime(df[x], errors="coerce")
    df = df.dropna(subset=[x])

    grouped = (
        df.groupby(pd.Grouper(key=x, freq="M"))
          .size()
          .reset_index(name="count")
    )

    fig = go.Figure(
        go.Scatter(
            x=grouped[x],
            y=grouped["count"],
            mode="lines+markers",
            line=dict(width=3, color="#3B82F6"),
            marker=dict(size=8),
            hovertemplate="<b>%{x|%b %Y}</b><br>Count: %{y}<extra></extra>"
        )
    )

    fig.update_layout(
        template=None,
        title=title,
        plot_bgcolor="#FAFAFA",
        paper_bgcolor="#FAFAFA",
        margin=dict(l=60, r=40, t=60, b=50),
        xaxis=dict(showgrid=False),
        yaxis=dict(
            tickmode="linear",
            dtick=1,
            gridcolor="#E5E7EB"
        )
    )
    return fig


# ---------- HEATMAP ----------
def render_heatmap(df, x, y, title):
    pivot = pd.pivot_table(df, index=y, columns=x, aggfunc="size", fill_value=0)

    fig = go.Figure(
        go.Heatmap(
            z=pivot.values,
            x=pivot.columns,
            y=pivot.index,
            colorscale="Blues"
        )
    )

    fig.update_layout(
        template=None,
        title=title,
        plot_bgcolor="#FAFAFA",
        paper_bgcolor="#FAFAFA",
        margin=dict(l=80, r=40, t=60, b=40)
    )
    return fig


# ---------- TREEMAP ----------
def render_treemap(df, path, title):
    """
    Robust treemap renderer:
    - Handles NULLs
    - Aggregates counts
    - Adds root node
    """

    # Drop rows with missing hierarchy values
    clean = df[path].dropna()

    if clean.empty:
        # Failsafe: show empty figure with message
        fig = go.Figure()
        fig.update_layout(
            title=f"{title} (No data)",
            template=None
        )
        return fig

    # Count occurrences per hierarchy
    grouped = clean.groupby(path).size().reset_index(name="count")

    # Build labels, parents, values
    labels = []
    parents = []
    values = []

    ROOT = "All Incidents"

    labels.append(ROOT)
    parents.append("")
    values.append(grouped["count"].sum())

    # First level
    level0 = grouped[path[0]].unique()
    for v in level0:
        labels.append(v)
        parents.append(ROOT)
        values.append(grouped[grouped[path[0]] == v]["count"].sum())

    # Deeper levels
    for _, row in grouped.iterrows():
        for i in range(1, len(path)):
            labels.append(row[path[i]])
            parents.append(row[path[i-1]])
            values.append(row["count"])

    fig = go.Figure(
        go.Treemap(
            labels=labels,
            parents=parents,
            values=values,
            branchvalues="total",
            textinfo="label+value",
            textfont=dict(
                size=16,
                family="system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI'"
            ),
            hovertemplate="<b>%{label}</b><br>Count: %{value}<extra></extra>"
        )
    )

    fig.update_layout(
        template=None,
        title=title,
        plot_bgcolor="#FAFAFA",
        paper_bgcolor="#FAFAFA",
        margin=dict(t=60, l=20, r=20, b=20)
    )

    return fig



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--table", required=True)
    p.add_argument("--plots", required=True)
    args = p.parse_args()

    # ---------- DATA LOADING ----------
    df = load_data(Path(args.input))
    layers = {args.table: df}

    # ---- Normalize EEZ country codes ONLY for attacks ----
    if args.table == "attacks":
        eez_col = None
        for c in ["country_code", "eez_country", "iso3", "flag"]:
            if c in df.columns:
                eez_col = c
                break

        if eez_col:
            df["country"] = (
                df[eez_col]
                .astype(str)
                .map(EEZ_COUNTRY_MAP)
                .fillna(df[eez_col])
            )
        else:
            df["country"] = "Unknown"

    defs = yaml.safe_load(open(BASE_DIR / "definitions" / f"{args.table}.yaml"))

    selected = args.plots.split(",")

    for plot in defs["plots"]:
        if plot["id"] not in selected:
            continue

        plot_type = plot["type"]
        drill = plot.get("drilldown", {})
        drill_fields = drill.get("fields", [])
        
        # FORCE bar charts to be drillable (NON-NEGOTIABLE)
        if plot_type == "bar":
            drill_mode = "single"
        else:
            drill_mode = drill.get("mode")
        
        x_field = plot.get("x")
        y_field = plot.get("y")

        if plot_type == "bar":
            fig = render_bar(df, plot["x"], plot["label"])
            # customdata is already set correctly in render_bar - DO NOT OVERRIDE
        elif plot_type == "line":
            fig = render_line(df, plot["x"], plot["label"])
        elif plot_type == "heatmap":
            fig = render_heatmap(df, plot["x"], plot["y"], plot["label"])
        elif plot_type == "treemap":
            try:
                fig = render_treemap(df, plot["path"], plot["label"])
            except Exception as e:
                print(f"Skipping treemap {plot['id']}: {e}")
                continue

        else:
            raise ValueError(f"Unsupported plot type: {plot_type}")

        html = template.render(
            plot_html=fig.to_html(include_plotlyjs="inline", full_html=False),
            records_json=df.to_dict(orient="records"),
            drill_fields=json.dumps(drill_fields),
            drill_mode=drill_mode,
            x_field=x_field,
            y_field=y_field
        )

        html_path = OUTPUT_DIR / f"{args.table}_{plot['id']}.html"
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html)


if __name__ == "__main__":
    main()
