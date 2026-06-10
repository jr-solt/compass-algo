"""Download and freeze real road networks for Phase 3.

Fetches each city in CITIES via OSMnx exactly once, simplifies the graph,
and saves it as GraphML under data/. All experiments load these frozen
files -- never the live Overpass API -- so results stay reproducible as
OpenStreetMap data changes.

Run: uv run python experiments/fetch_data.py
"""

from pathlib import Path

import osmnx as ox

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# (lat, lon, radius_m) -- point queries avoid geocoding ambiguity.
CITIES = {
    "athens_center": (37.9838, 23.7275, 3000),
}


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    for name, (lat, lon, dist) in CITIES.items():
        target = DATA_DIR / f"{name}.graphml"
        if target.exists():
            print(f"skip {name}: already frozen at {target}")
            continue
        print(f"fetching {name}: ({lat}, {lon}) radius {dist} m ...")
        graph = ox.graph_from_point((lat, lon), dist=dist, network_type="drive")
        ox.save_graphml(graph, target)
        print(f"saved {target} ({graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges)")


if __name__ == "__main__":
    main()
