"""City of Melbourne building data (Q3), served by an Opendatasoft portal."""

from __future__ import annotations

import urllib.parse
from collections import Counter
from collections.abc import Iterator, Mapping
from typing import Any

from wingman.probe import numeric_summary

PORTAL = "https://data.melbourne.vic.gov.au"
FOOTPRINTS_2023 = "2023-building-footprints"
API = f"{PORTAL}/api/explore/v2.1"


def dataset_url(dataset_id: str) -> str:
    return f"{API}/catalog/datasets/{urllib.parse.quote(dataset_id)}"


def exports_url(dataset_id: str) -> str:
    return f"{dataset_url(dataset_id)}/exports"


def export_url(dataset_id: str, fmt: str = "geojson", limit: int | None = None) -> str:
    query = f"?{urllib.parse.urlencode({'limit': limit})}" if limit is not None else ""
    return f"{dataset_url(dataset_id)}/exports/{fmt}{query}"


def search_url(text: str, limit: int = 20) -> str:
    params = {"where": f'search("{text}")', "select": "dataset_id", "limit": limit}
    return f"{API}/catalog/datasets?{urllib.parse.urlencode(params)}"


def summarize_dataset_meta(meta: Any) -> dict[str, Any]:
    """Title, licence, record count, dates and fields of a catalog dataset record."""
    if not isinstance(meta, Mapping):
        return {"error": "unexpected response"}
    default = (meta.get("metas") or {}).get("default") or {}
    fields = [
        {
            "name": f.get("name"),
            "type": f.get("type"),
            "label": f.get("label"),
            "description": (f.get("description") or "")[:200] or None,
        }
        for f in meta.get("fields") or []
        if isinstance(f, Mapping)
    ]
    return {
        "dataset_id": meta.get("dataset_id"),
        "title": default.get("title"),
        "license": default.get("license"),
        "license_url": default.get("license_url"),
        "attributions": default.get("attributions"),
        "records_count": default.get("records_count"),
        "modified": default.get("modified"),
        "fields": fields,
    }


def _coordinates(geometry: Any) -> Iterator[tuple[float, float]]:
    """All (x, y) positions of a GeoJSON geometry."""

    def walk(c: Any) -> Iterator[tuple[float, float]]:
        if (
            isinstance(c, list | tuple)
            and len(c) >= 2
            and all(isinstance(v, int | float) for v in c[:2])
        ):
            yield float(c[0]), float(c[1])
        elif isinstance(c, list | tuple):
            for item in c:
                yield from walk(item)

    if isinstance(geometry, Mapping):
        if geometry.get("type") == "GeometryCollection":
            for g in geometry.get("geometries") or []:
                yield from _coordinates(g)
        else:
            yield from walk(geometry.get("coordinates"))


def summarize_geojson(obj: Any) -> dict[str, Any]:
    """Feature count, geometry types, property keys and numeric property summaries."""
    features = obj.get("features") if isinstance(obj, Mapping) else None
    if not isinstance(features, list):
        return {"error": "not a GeoJSON FeatureCollection"}
    geometry_types: Counter[str] = Counter()
    keys: Counter[str] = Counter()
    numeric: dict[str, list[float]] = {}
    xs, ys = [], []
    for feature in features:
        if not isinstance(feature, Mapping):
            continue
        geometry = feature.get("geometry")
        geometry_types[str(geometry.get("type") if isinstance(geometry, Mapping) else None)] += 1
        for x, y in _coordinates(geometry):
            xs.append(x)
            ys.append(y)
        for key, value in (feature.get("properties") or {}).items():
            keys[key] += 1
            if isinstance(value, int | float) and not isinstance(value, bool):
                numeric.setdefault(key, []).append(float(value))
    return {
        "n_features": len(features),
        "geometry_types": dict(geometry_types),
        "property_keys": dict(keys),
        "numeric_properties": {k: numeric_summary(v) for k, v in sorted(numeric.items())},
        "x_range": [min(xs), max(xs)] if xs else None,
        "y_range": [min(ys), max(ys)] if ys else None,
    }
