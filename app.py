"""GreenPath AI — a small, resilient hackathon MVP.

Run with: streamlit run app.py
The app uses City of Melbourne Open Data when it is available.  It deliberately
falls back to transparent demo metrics so the judging demo is not dependent on
an external API.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import hypot
from pathlib import Path
from typing import Iterable

import folium
import pandas as pd
import requests
import streamlit as st
from folium.plugins import Fullscreen
from streamlit_folium import st_folium


API_BASE = "https://data.melbourne.vic.gov.au/api/explore/v2.1/catalog/datasets"
TREE_DATASET = "trees-with-species-and-dimensions-urban-forest"
COUNT_DATASET = "pedestrian-counting-system-monthly-counts-per-hour"
SENSOR_DATASET = "pedestrian-counting-system-sensor-locations"
CBD = (-37.8136, 144.9631)

# The MVP is intentionally anchored to one curated journey; its geometries are
# hand-selected walking corridors, not a claim of turn-by-turn navigation.
PLACES = {
    "Federation Square": (-37.81798, 144.96907),
    "Melbourne Museum": (-37.80321, 144.97177),
    "Flinders Street Station": (-37.81831, 144.96697),
    "Melbourne Central": (-37.81002, 144.96210),
    "Queen Victoria Market": (-37.80627, 144.95679),
    "State Library Victoria": (-37.80991, 144.96517),
    "Carlton Gardens": (-37.80432, 144.97197),
    "Royal Exhibition Building": (-37.80466, 144.97150),
    "Treasury Gardens": (-37.81473, 144.97472),
    "Parliament House": (-37.81131, 144.97373),
    "Southbank Promenade": (-37.82113, 144.96574),
    "Docklands Park": (-37.81510, 144.94628),
    "Flagstaff Gardens": (-37.81061, 144.95474),
    "Bourke Street Mall": (-37.81366, 144.96495),
    "Chinatown": (-37.81057, 144.96864),
}
DEFAULT_START = "Federation Square"
DEFAULT_END = "Melbourne Museum"
ROUTER_URL = "https://routing.openstreetmap.de/routed-foot/route/v1/driving"


@dataclass(frozen=True)
class Route:
    key: str
    label: str
    icon: str
    coordinates: tuple[tuple[float, float], ...]
    minutes: int
    kilometres: float
    fallback_green: float
    fallback_quiet: float


ROUTES = (
    Route(
        "fast",
        "Fastest",
        "",
        ((-37.81798, 144.96907), (-37.8142, 144.9686), (-37.8108, 144.9682),
         (-37.8071, 144.9687), (-37.80321, 144.97177)),
        14, 1.1, 54, 35,
    ),
    Route(
        "green",
        "Greenest",
        "",
        ((-37.81798, 144.96907), (-37.8165, 144.9717), (-37.8128, 144.9731),
         (-37.8085, 144.9734), (-37.8053, 144.9743), (-37.80321, 144.97177)),
        17, 1.3, 91, 72,
    ),
    Route(
        "quiet",
        "Quietest",
        "",
        ((-37.81798, 144.96907), (-37.8162, 144.9655), (-37.8120, 144.9620),
         (-37.8078, 144.9630), (-37.8045, 144.9665), (-37.80321, 144.97177)),
        16, 1.2, 72, 86,
    ),
)


def api_records(dataset: str, params: dict[str, object]) -> list[dict]:
    """Fetch OpenDataSoft v2.1 records, respecting its 100-record page limit."""
    requested = int(params.get("limit", 100))
    records: list[dict] = []
    for offset in range(0, requested, 100):
        page_params = {**params, "limit": min(100, requested - offset), "offset": offset}
        try:
            response = requests.get(
                f"{API_BASE}/{dataset}/records", params=page_params, timeout=8
            )
            response.raise_for_status()
            page = response.json().get("results", [])
        except (requests.RequestException, ValueError):
            return records
        records.extend(page)
        if len(page) < page_params["limit"]:
            break
    return records


@st.cache_data(ttl=60 * 60, show_spinner=False)
def load_trees() -> pd.DataFrame:
    """Get a CBD-sized tree subset; avoids loading the full urban forest."""
    records = api_records(
        TREE_DATASET,
        {
            "limit": 500,
            "where": (
                "latitude >= -37.825 AND latitude <= -37.798 "
                "AND longitude >= 144.950 AND longitude <= 144.982"
            ),
        },
    )
    frame = pd.DataFrame(records)
    expected = {"latitude", "longitude"}
    if expected.issubset(frame.columns):
        frame["latitude"] = pd.to_numeric(frame["latitude"], errors="coerce")
        frame["longitude"] = pd.to_numeric(frame["longitude"], errors="coerce")
        return frame.dropna(subset=["latitude", "longitude"])
    return pd.DataFrame(columns=["latitude", "longitude"])


@st.cache_data(ttl=15 * 60, show_spinner=False)
def load_pedestrian_activity() -> pd.DataFrame:
    """Join hourly counts to their physical sensor locations via location_id."""
    counts = pd.DataFrame(api_records(
        COUNT_DATASET,
        {"limit": 500, "order_by": "sensing_date desc, hourday desc"},
    ))
    sensors = pd.DataFrame(api_records(SENSOR_DATASET, {"limit": 500}))
    if counts.empty or sensors.empty:
        return pd.DataFrame(columns=["location_id", "latitude", "longitude", "activity"])

    # The portal has used a few labels across exports.  Normalise defensively.
    counts.columns = [str(c).lower() for c in counts.columns]
    sensors.columns = [str(c).lower() for c in sensors.columns]
    count_col = next(
        (c for c in ("pedestriancount", "total_of_directions", "total_of_pedestrians") if c in counts),
        None,
    )
    if not count_col or "location_id" not in counts or "location_id" not in sensors:
        return pd.DataFrame(columns=["location_id", "latitude", "longitude", "activity"])
    columns = [c for c in ("location_id", "latitude", "longitude", "sensor_name", "status") if c in sensors]
    joined = counts.merge(sensors[columns], on="location_id", how="inner")
    joined["activity"] = pd.to_numeric(joined[count_col], errors="coerce")
    joined["latitude"] = pd.to_numeric(joined["latitude"], errors="coerce")
    joined["longitude"] = pd.to_numeric(joined["longitude"], errors="coerce")
    return joined.dropna(subset=["latitude", "longitude", "activity"])


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def load_locations() -> pd.DataFrame:
    """Curated, recognisable City of Melbourne destinations for offline use."""
    return pd.DataFrame([
        {"label": name, "name": name, "latitude": lat, "longitude": lon}
        for name, (lat, lon) in PLACES.items()
    ])


@st.cache_data(ttl=60 * 60, show_spinner=False)
def search_places(query: str) -> pd.DataFrame:
    """Search real named places in and around the City of Melbourne via OSM."""
    if len(query.strip()) < 3:
        return pd.DataFrame(columns=["label", "name", "latitude", "longitude"])
    try:
        response = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": f"{query}, Melbourne, Victoria", "format": "jsonv2", "limit": 8,
                    "viewbox": "144.90,-37.78,145.02,-37.85", "bounded": 1},
            headers={"User-Agent": "GreenPath-AI-hackathon-MVP/0.1"}, timeout=10,
        )
        response.raise_for_status()
        records = response.json()
        return pd.DataFrame([{"label": item["display_name"], "name": item["display_name"],
                              "latitude": float(item["lat"]), "longitude": float(item["lon"])} for item in records])
    except (requests.RequestException, ValueError, KeyError):
        return pd.DataFrame(columns=["label", "name", "latitude", "longitude"])


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def search_streets(query: str) -> pd.DataFrame:
    """Return matching City of Melbourne street/laneway segments as suggestions."""
    term = query.strip().replace("'", "''")
    if len(term) < 3:
        return pd.DataFrame(columns=["label", "name", "latitude", "longitude"])
    records = api_records(
        "road-corridors",
        {"limit": 100, "where": f"seg_descr ILIKE '%{term}%'"},
    )
    options = []
    for record in records:
        point = record.get("geo_point_2d")
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            continue
        description = record.get("seg_descr")
        if description:
            options.append({"label": f"Street · {description}", "name": description,
                            "latitude": float(point[0]), "longitude": float(point[1])})
    return pd.DataFrame(options).drop_duplicates("label") if options else pd.DataFrame(columns=["label", "name", "latitude", "longitude"])


@st.cache_data(ttl=10 * 60, show_spinner=False)
def walking_route(
    points: tuple[tuple[float, float], ...],
    key: str = "walking",
    label: str = "Walking route",
    icon: str = "",
    fallback_green: float = 50,
    fallback_quiet: float = 50,
) -> Route | None:
    """Route through supplied waypoints using a pedestrian-focused OSM profile."""
    coordinates = ";".join(f"{lon},{lat}" for lat, lon in points)
    url = f"{ROUTER_URL}/{coordinates}"
    try:
        response = requests.get(
            url,
            params={"overview": "full", "geometries": "geojson", "alternatives": "false"},
            headers={"User-Agent": "GreenPath-AI-hackathon-MVP/0.1"},
            timeout=12,
        )
        response.raise_for_status()
        route = response.json()["routes"][0]
        geometry = tuple((lat, lon) for lon, lat in route["geometry"]["coordinates"])
        return Route(key, label, icon, geometry, max(1, round(route["duration"] / 60)), round(route["distance"] / 1000, 1), fallback_green, fallback_quiet)
    except (requests.RequestException, ValueError, KeyError, IndexError):
        return None


def curated_walkable_routes() -> tuple[tuple[Route, ...], bool]:
    """Snap the three demo corridors to walkable paths; retain offline demo fallback."""
    snapped: list[Route] = []
    fully_snapped = True
    for template in ROUTES:
        route = walking_route(
            template.coordinates,
            template.key,
            template.label,
            template.icon,
            template.fallback_green,
            template.fallback_quiet,
        )
        if route is None:
            fully_snapped = False
            route = template
        snapped.append(route)
    return tuple(snapped), fully_snapped


def custom_walkable_routes(start: tuple[float, float], end: tuple[float, float]) -> tuple[Route, ...]:
    """Create three walkable candidates via small, opposite-side corridor offsets."""
    mid_lat, mid_lon = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
    delta_lat, delta_lon = end[0] - start[0], end[1] - start[1]
    length = max(hypot(delta_lat, delta_lon), 0.0001)
    # ~200m lateral offset in the CBD; the foot router snaps each candidate to paths.
    offset_lat, offset_lon = -delta_lon / length * 0.002, delta_lat / length * 0.002
    specifications = (
        ("fast", "Fastest", "", (start, end), 50, 50),
        ("green", "Greenest", "", (start, (mid_lat + offset_lat, mid_lon + offset_lon), end), 75, 55),
        ("quiet", "Quietest", "", (start, (mid_lat - offset_lat, mid_lon - offset_lon), end), 55, 75),
    )
    routes = []
    for key, label, icon, points, green, quiet in specifications:
        route = walking_route(points, key, label, icon, green, quiet)
        if route is not None:
            routes.append(route)
    return tuple(routes)


def point_to_segment_distance(point: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    """Approximate local distance in degrees; sufficient for a small CBD buffer."""
    px, py = point[1], point[0]
    ax, ay = a[1], a[0]
    bx, by = b[1], b[0]
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return hypot(px - ax, py - ay)
    t = max(0, min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return hypot(px - (ax + t * dx), py - (ay + t * dy))


def nearby(frame: pd.DataFrame, route: Route, radius_degrees: float) -> pd.DataFrame:
    if frame.empty:
        return frame
    route_pairs = list(zip(route.coordinates, route.coordinates[1:]))
    distances = frame.apply(
        lambda row: min(
            point_to_segment_distance((row.latitude, row.longitude), start, end)
            for start, end in route_pairs
        ),
        axis=1,
    )
    return frame.loc[distances <= radius_degrees]


def metric_table(routes: Iterable[Route], trees: pd.DataFrame, activity: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """Return 0–100 comparable route metrics, with a safe demo-data fallback."""
    real_data = not trees.empty and not activity.empty
    rows = []
    for route in routes:
        tree_count = len(nearby(trees, route, 0.00065)) if not trees.empty else None
        nearby_activity = nearby(activity, route, 0.0011)
        activity_value = nearby_activity.activity.mean() if not nearby_activity.empty else None
        rows.append({
            "key": route.key, "route": route.label, "minutes": route.minutes,
            "kilometres": route.kilometres, "tree_count": tree_count,
            "activity": activity_value, "green": route.fallback_green,
            "quiet": route.fallback_quiet,
        })
    table = pd.DataFrame(rows)
    if not trees.empty and table.tree_count.notna().any():
        upper = max(table.tree_count.max(), 1)
        table["green"] = (table.tree_count / upper * 100).round()
    if not activity.empty and table.activity.notna().any():
        upper = max(table.activity.max(), 1)
        table["quiet"] = (100 - (table.activity / upper * 100)).clip(0, 100).round()
    fastest = table.minutes.min()
    slowest = table.minutes.max()
    table["fast"] = 100 if fastest == slowest else ((slowest - table.minutes) / (slowest - fastest) * 100).round()
    return table, real_data


def choose_route(metrics: pd.DataFrame, preference: str) -> pd.Series:
    weights = {
        "Fast": {"fast": .70, "green": .15, "quiet": .15},
        "Green": {"fast": .15, "green": .70, "quiet": .15},
        "Quiet": {"fast": .15, "green": .15, "quiet": .70},
        "Balanced": {"fast": .33, "green": .34, "quiet": .33},
    }[preference]
    scored = metrics.copy()
    scored["overall"] = sum(scored[name] * weight for name, weight in weights.items())
    return scored.loc[scored.overall.idxmax()]


def add_map(selected_key: str, routes: Iterable[Route], start: tuple[float, float], end: tuple[float, float], trees: pd.DataFrame, activity: pd.DataFrame, show_trees: bool, show_activity: bool) -> folium.Map:
    fmap = folium.Map(location=CBD, zoom_start=15, tiles="OpenStreetMap", control_scale=True)
    Fullscreen(position="topright").add_to(fmap)
    if show_trees and not trees.empty:
        tree_layer = folium.FeatureGroup(name="Mapped trees", show=True)
        # A capped sample keeps the browser responsive while preserving context.
        for row in trees.head(400).itertuples():
            folium.CircleMarker((row.latitude, row.longitude), radius=2, color="#2E7D32", fill=True,
                                fill_opacity=.45, weight=0).add_to(tree_layer)
        tree_layer.add_to(fmap)
    if show_activity and not activity.empty:
        activity_layer = folium.FeatureGroup(name="Relative pedestrian activity", show=True)
        low, high = activity.activity.quantile([.4, .8])
        for row in activity.groupby("location_id", as_index=False).agg({"latitude": "first", "longitude": "first", "activity": "mean"}).itertuples():
            status, colour = ("Low", "#2E7D32") if row.activity <= low else (("High", "#C62828") if row.activity >= high else ("Moderate", "#F9A825"))
            folium.CircleMarker((row.latitude, row.longitude), radius=7, color=colour, fill=True, fill_opacity=.8,
                                popup=f"Relative pedestrian activity: {status}").add_to(activity_layer)
        activity_layer.add_to(fmap)
    route_colours = {
        "fast": "#D32F2F",   # red
        "green": "#2E7D32",  # green
        "quiet": "#1565C0",  # blue
    }
    for route in routes:
        selected = route.key == selected_key
        folium.PolyLine(
            route.coordinates,
            color=route_colours.get(route.key, "#6A1B9A"),
            weight=8 if selected else 4,
            opacity=1 if selected else .65,
            tooltip=route.label,
        ).add_to(fmap)
    folium.Marker(start, tooltip="Start", icon=folium.Icon(color="green", icon="play")).add_to(fmap)
    folium.Marker(end, tooltip="Destination", icon=folium.Icon(color="red", icon="flag")).add_to(fmap)
    folium.LayerControl(collapsed=True).add_to(fmap)
    return fmap


def main() -> None:
    st.set_page_config(page_title="GreenPath AI", layout="wide")
    st.title("GreenPath AI")
    st.caption("The route that understands what matters to you.")

    locations = load_locations()
    default_start_label = DEFAULT_START
    default_end_label = DEFAULT_END
    with st.sidebar:
        st.header("Plan your walk")
        from_options = locations
        from_label = st.selectbox("From", from_options.label.tolist(), index=from_options.label.tolist().index(default_start_label))
        to_options = locations
        to_label = st.selectbox("To", to_options.label.tolist(), index=to_options.label.tolist().index(default_end_label))
        preference = st.radio("What matters most?", ["Balanced", "Green", "Quiet", "Fast"])
        st.divider()
        st.subheader("Map layers")
        show_trees = st.checkbox("Mapped trees", value=True)
        show_activity = st.checkbox("Pedestrian activity near sensors", value=True)
        st.caption("Choose a City of Melbourne landmark.")

    trees = load_trees()
    activity = load_pedestrian_activity()
    start_row = from_options.loc[from_options.label == from_label].iloc[0]
    end_row = to_options.loc[to_options.label == to_label].iloc[0]
    start = (float(start_row.latitude), float(start_row.longitude))
    end = (float(end_row.latitude), float(end_row.longitude))
    is_curated_demo = from_label == default_start_label and to_label == default_end_label
    active_routes: tuple[Route, ...]
    routes_are_walkable = True
    if is_curated_demo:
        with st.spinner("Aligning demo alternatives to walkable paths…"):
            active_routes, routes_are_walkable = curated_walkable_routes()
    elif from_label == to_label:
        st.warning("Choose two different locations.")
        return
    else:
        with st.spinner("Finding three walkable route candidates…"):
            active_routes = custom_walkable_routes(start, end)
        if len(active_routes) != 3:
            st.error("The public walking router could not produce all three route candidates. Please retry.")
            return

    metrics, real_metrics = metric_table(active_routes, trees, activity)
    recommended = choose_route(metrics, preference)
    selected_key = st.session_state.get("selected_route", recommended.key)
    if selected_key not in metrics.key.tolist():
        selected_key = recommended.key
    # A custom journey has one route ("walking"), while the curated journey
    # has three. Reset the prior selection when the available routes change.
    st.session_state.selected_route = selected_key

    if real_metrics:
        st.success("Using available City of Melbourne Open Data for route indicators.")
    else:
        st.info("Showing cached demo route indicators because one or more City data feeds are unavailable.")
    if not routes_are_walkable:
        st.warning("The walking router is temporarily unavailable, so the curated demo corridor lines are shown as a fallback.")

    cards = st.columns(3)
    for column, route in zip(cards, active_routes):
        row = metrics.loc[metrics.key == route.key].iloc[0]
        with column:
            st.subheader(route.label)
            st.write(f"**{int(row.minutes)} min** · {row.kilometres:.1f} km")
            st.caption(f"Green exposure: {int(row.green)}/100 · Quietness: {int(row.quiet)}/100")
            if st.button("Select route", key=route.key, type="primary" if route.key == selected_key else "secondary"):
                st.session_state.selected_route = route.key
                st.rerun()

    selected = metrics.loc[metrics.key == selected_key].iloc[0]
    st.subheader("GreenPath recommends")
    st.write(
        f"**{recommended.route}** best matches **{preference}**. "
        f"The selected route takes {int(selected.minutes)} minutes, with a green exposure score of "
        f"{int(selected.green)}/100 and a quietness score of {int(selected.quiet)}/100."
    )
    st_folium(add_map(selected_key, active_routes, start, end, trees, activity, show_trees, show_activity), height=575, use_container_width=True, returned_objects=[])

    with st.expander("Data & methodology"):
        st.markdown(
            "**Green exposure** is a relative indicator derived from mapped City of Melbourne tree locations near each demo route. "
            "**Quietness** is derived from relative pedestrian activity at nearby available sensors. "
            "They are demonstration indicators—not measures of shade, temperature, or complete city-wide pedestrian density.\n\n"
            "Data sources: [Urban Forest trees](https://data.melbourne.vic.gov.au/explore/dataset/trees-with-species-and-dimensions-urban-forest/) and "
            "[Pedestrian Counting System](https://data.melbourne.vic.gov.au/explore/dataset/pedestrian-counting-system-monthly-counts-per-hour/)."
        )


if __name__ == "__main__":
    main()
