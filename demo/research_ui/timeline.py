"""A request-clock view of budget and recorded supervisor events."""

import plotly.graph_objects as go

from research_ui.components import AMBER, BLUE, TEAL


def timeline_figure(result):
    budget = result["requested_deadline_s"] * 1000
    first = result.get("time_to_first_evidence_ms")
    returned = result.get("actual_return_ms")
    events = (
        ("First evidence observed", first, TEAL, "circle"),
        ("Internal return", returned, BLUE, "diamond"),
        ("Requested budget", budget, AMBER, "line-ns-open"),
    )
    figure = go.Figure()
    if returned is not None and returned > budget:
        figure.add_vrect(x0=budget, x1=returned, fillcolor=AMBER, opacity=0.16, line_width=0)
    figure.add_vline(x=budget, line=dict(color=AMBER, dash="dot", width=1), opacity=0.7)
    for label, value, color, symbol in events:
        if value is not None:
            figure.add_scatter(
                x=[0, value], y=[label, label], mode="lines", line=dict(color=color, width=2),
                hoverinfo="skip", showlegend=False,
            )
            figure.add_scatter(
                x=[value], y=[label], mode="markers", marker=dict(color=color, symbol=symbol, size=12),
                hovertemplate=f"{label}<br>%{{x:,.2f}} ms<extra></extra>", showlegend=False,
            )
    figure.update_layout(
        height=255, hovermode="closest", margin=dict(l=4, r=25, t=10, b=40),
        xaxis=dict(title="Elapsed time from request start (ms)", rangemode="tozero"),
        yaxis=dict(categoryorder="array", categoryarray=[name for name, *_ in reversed(events)], fixedrange=True),
    )
    return figure
