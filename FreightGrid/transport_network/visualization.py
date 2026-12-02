"""Plotly figure builders for the transport network (they only build figures; they never call Streamlit).

Cities are placed by longitude (x) and latitude (y). If any coordinate is missing a circular layout
is used instead. Roads that are not "Open" are drawn dashed grey; one-way roads get an arrowhead.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import plotly.graph_objects as go

from .graph import Graph

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f"]
ROAD_COLOR = "#8aa0b5"
CLOSED_COLOR = "#b8b8b8"
ACCENT = "#e4572e"
NODE_COLOR = "#1f4e79"
HUB_SIZE = {"Major Hub": 24, "Regional Hub": 18, "Local Hub": 14}

EdgeRecord = Dict[str, Any]


def _edge_records(source: Union[Graph, Iterable[Mapping[str, Any]]]) -> List[EdgeRecord]:
    """Normalise a Graph or a list of road dicts to {source, destination, bidirectional, status}."""
    if isinstance(source, Graph):
        records: List[EdgeRecord] = []
        seen = set()
        for u, v, w in source.edges():
            if (v, u) in seen:
                continue
            both = source.has_edge(v, u) and source.weight(v, u) == w
            seen.add((u, v))
            records.append({"source": u, "destination": v, "bidirectional": both, "status": "Open", "distance": w})
        return records
    return [
        {
            "source": r["source"],
            "destination": r["destination"],
            "bidirectional": bool(r.get("is_bidirectional", True)),
            "status": r.get("route_status", "Open"),
            "distance": r.get("distance"),
        }
        for r in source
    ]


def _positions(locations: Sequence[Mapping[str, Any]], names: Sequence[str]) -> Dict[str, Tuple[float, float]]:
    coordinates = {
        loc["city_name"]: (loc.get("longitude"), loc.get("latitude")) for loc in locations
    }
    if names and all(
        name in coordinates and coordinates[name][0] is not None and coordinates[name][1] is not None
        for name in names
    ):
        return {name: (float(coordinates[name][0]), float(coordinates[name][1])) for name in names}
    count = max(len(names), 1)
    return {
        name: (math.cos(2 * math.pi * i / count), math.sin(2 * math.pi * i / count))
        for i, name in enumerate(names)
    }


def _all_names(locations: Sequence[Mapping[str, Any]], edges: Sequence[EdgeRecord]) -> List[str]:
    names: List[str] = [loc["city_name"] for loc in locations]
    for edge in edges:
        for city in (edge["source"], edge["destination"]):
            if city not in names:
                names.append(city)
    return names


def _line_trace(segments: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]], color: str, width: float,
                dash: str, name: str) -> go.Scatter:
    xs: List[Optional[float]] = []
    ys: List[Optional[float]] = []
    for (x0, y0), (x1, y1) in segments:
        xs.extend([x0, x1, None])
        ys.extend([y0, y1, None])
    return go.Scatter(x=xs, y=ys, mode="lines", line={"color": color, "width": width, "dash": dash},
                      hoverinfo="skip", name=name)


def _arrow(fig: go.Figure, start: Tuple[float, float], end: Tuple[float, float], color: str) -> None:
    head = (start[0] + 0.8 * (end[0] - start[0]), start[1] + 0.8 * (end[1] - start[1]))
    fig.add_annotation(x=head[0], y=head[1], ax=start[0], ay=start[1], xref="x", yref="y", axref="x", ayref="y",
                       showarrow=True, arrowhead=3, arrowsize=1.2, arrowwidth=1.5, arrowcolor=color, text="")


def network_figure(
    graph_or_roads: Union[Graph, Iterable[Mapping[str, Any]]],
    locations: Sequence[Mapping[str, Any]],
    highlight_path: Optional[Sequence[str]] = None,
    highlight_edges: Optional[Iterable[Tuple[str, str]]] = None,
    node_colors: Optional[Mapping[str, str]] = None,
    title: str = "",
) -> go.Figure:
    """Draw the network. ``highlight_path`` (list of cities) and ``highlight_edges`` (pairs) are drawn
    thick in the accent colour; ``node_colors`` maps city name -> colour."""
    edges = _edge_records(graph_or_roads)
    names = _all_names(locations, edges)
    position = _positions(locations, names)
    meta = {loc["city_name"]: loc for loc in locations}

    highlighted = set()
    if highlight_path:
        highlighted |= set(zip(highlight_path, highlight_path[1:]))
    for pair in highlight_edges or []:
        highlighted.add(tuple(pair))
    highlighted_undirected = highlighted | {(b, a) for a, b in highlighted}
    path_nodes = set(highlight_path or [])
    for a, b in highlighted:
        path_nodes.update((a, b))

    open_segments, closed_segments = [], []
    fig = go.Figure()
    for edge in edges:
        u, v = edge["source"], edge["destination"]
        if u not in position or v not in position:
            continue
        segment = (position[u], position[v])
        is_highlighted = (u, v) in highlighted_undirected
        if edge["status"] != "Open":
            closed_segments.append(segment)
        elif not is_highlighted:
            open_segments.append(segment)
        if not edge["bidirectional"] and edge["status"] == "Open":
            _arrow(fig, position[u], position[v], ROAD_COLOR)
    if open_segments:
        fig.add_trace(_line_trace(open_segments, ROAD_COLOR, 2, "solid", "Open road"))
    if closed_segments:
        fig.add_trace(_line_trace(closed_segments, CLOSED_COLOR, 2, "dash", "Closed / maintenance"))
    if highlighted:
        seg = [(position[a], position[b]) for a, b in highlighted if a in position and b in position]
        fig.add_trace(_line_trace(seg, ACCENT, 5, "solid", "Highlighted"))
        for a, b in highlighted:
            if a in position and b in position:
                _arrow(fig, position[a], position[b], ACCENT)

    colors = [(node_colors or {}).get(n, ACCENT if n in path_nodes else NODE_COLOR) for n in names]
    fig.add_trace(
        go.Scatter(
            x=[position[n][0] for n in names],
            y=[position[n][1] for n in names],
            mode="markers+text",
            text=names,
            textposition="top center",
            marker={"size": [HUB_SIZE.get(meta.get(n, {}).get("hub_type", ""), 16) for n in names],
                    "color": colors, "line": {"width": 1, "color": "white"}},
            hovertext=[f"{n} ({meta[n].get('state', '?')}, {meta[n].get('hub_type', '?')})" if n in meta else n for n in names],
            hoverinfo="text",
            name="Cities",
            showlegend=False,
        )
    )
    fig.update_layout(
        title=title, height=520, margin={"l": 10, "r": 10, "t": 50 if title else 10, "b": 10},
        xaxis={"visible": False}, yaxis={"visible": False, "scaleanchor": None},
        plot_bgcolor="white", legend={"orientation": "h", "y": -0.05},
    )
    return fig


def route_figure(
    locations: Sequence[Mapping[str, Any]],
    roads: Iterable[Mapping[str, Any]],
    full_path: Sequence[str],
    stop_order: Sequence[str],
    depot: str,
) -> go.Figure:
    """Network with the delivery route highlighted and numbered stops (depot labelled 'Depot')."""
    fig = network_figure(roads, locations, highlight_path=list(full_path), title="Delivery route")
    edges = _edge_records(roads)
    position = _positions(locations, _all_names(locations, edges))
    labels, xs, ys = [], [], []
    for index, city in enumerate(stop_order):
        if city not in position:
            continue
        xs.append(position[city][0])
        ys.append(position[city][1])
        labels.append("Depot" if city == depot and index == 0 else str(index))
    fig.add_trace(
        go.Scatter(x=xs, y=ys, mode="markers+text", text=labels, textposition="bottom center",
                   marker={"size": 10, "color": "#222222", "symbol": "diamond"},
                   textfont={"color": "#222222", "size": 13}, hoverinfo="skip", name="Stop order", showlegend=False)
    )
    return fig


def components_figure(
    graph: Graph, locations: Sequence[Mapping[str, Any]], components: Sequence[Sequence[str]], title: str = ""
) -> go.Figure:
    """Colour every city by the index of the component it belongs to."""
    node_colors = {city: PALETTE[i % len(PALETTE)] for i, component in enumerate(components) for city in component}
    return network_figure(graph, locations, node_colors=node_colors, title=title)


def heatmap_figure(vertices: Sequence[str], matrix: Sequence[Sequence[float]], title: str = "") -> go.Figure:
    """Distance matrix heat map; unreachable pairs (inf) are blank."""
    z = [[None if value == float("inf") else value for value in row] for row in matrix]
    text = [["∞" if value == float("inf") else f"{value:g}" for value in row] for row in matrix]
    fig = go.Figure(
        go.Heatmap(z=z, x=list(vertices), y=list(vertices), text=text, texttemplate="%{text}",
                   colorscale="Blues", colorbar={"title": "km"}, hoverongaps=False)
    )
    fig.update_layout(title=title, height=560, margin={"l": 10, "r": 10, "t": 50, "b": 10},
                      yaxis={"autorange": "reversed"})
    return fig
