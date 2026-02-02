# plot_style.py
import plotly.graph_objects as go

COLORS = [
    "#3B82F6", "#8B5CF6", "#EC4899", "#10B981",
    "#F59E0B", "#EF4444", "#06B6D4", "#6366F1",
    "#14B8A6", "#F97316"
]

FONT = "system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Ubuntu, Cantarell, sans-serif"

def adaptive_ticks(max_val: int):
    """
    Generate clean integer tick values based on data range.
    """
    if max_val <= 10:
        step = 1
    elif max_val <= 25:
        step = 2
    elif max_val <= 50:
        step = 5
    elif max_val <= 100:
        step = 10
    elif max_val <= 250:
        step = 25
    else:
        step = 50

    return list(range(0, max_val + step, step))

def apply_bar_style(fig: go.Figure, title: str):
    fig.update_traces(
        textposition="outside",
        cliponaxis=False,
        marker=dict(line=dict(width=0), opacity=1.0),
        textfont=dict(size=14, family=FONT, color="#1F2937"),
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Incidents: <b>%{y}</b><br>"
            "<i>Click to view details</i>"
            "<extra></extra>"
        )
    )

    max_y = int(max(fig.data[0].y)) if fig.data and fig.data[0].y is not None else 0
    fig.update_layout(
        template=None,
        colorway=COLORS,
        title=dict(
            text=f"<b>{title}</b>",
            x=0.5,
            xanchor="center",
            y=0.98,
            yanchor="top",
            font=dict(size=24, family=FONT, color="#111827")
        ),
        bargap=0.25,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FAFAFA",
        font=dict(family=FONT),
        margin=dict(t=100, b=60, l=60, r=60),
        xaxis=dict(
            title="",
            showgrid=False,
            showline=True,
            linewidth=1,
            linecolor="#E5E7EB",
            fixedrange=True,
            tickfont=dict(size=13, family=FONT, color="#374151")
        ),
        yaxis=dict(
            title="",
            tickmode="array",
            tickvals=adaptive_ticks(max_y),
            tickfont=dict(
                size=12,
                family=FONT,
                color="#6B7280"
            ),
            showgrid=True,
            gridcolor="rgba(0,0,0,0.05)",
            gridwidth=1,
            zeroline=False,
            showline=False,
            fixedrange=True
        ),
        hoverlabel=dict(
            bgcolor="#1F2937",
            font_size=13,
            font_family=FONT
        )
    )
