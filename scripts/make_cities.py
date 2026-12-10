"""Pick the cities the live forecast covers and list the places people can look them up by.

    uv run python scripts/make_cities.py

Downloads GeoNames' list of places with more than 15,000 people and its region names into
data/geonames (about 3.5 MB) unless they are already there. Writes models/cities.json, the
forecast cities (every city of at least 500,000 people, every capital, and the biggest town
wherever those are more than 300 km away), and models/places.json, every place with the
nearest forecast city and how far away it is, which the page searches.
results/live/cities.json says how far people are sent.

GeoNames is licensed under CC BY 4.0 and changes a little every day, so the files say the date
of the download.
"""

import argparse
import json
import ssl
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import certifi
import numpy as np

from weather_forecaster.cities import (
    CAPITAL,
    GEONAMES_URL,
    MAJOR_POPULATION,
    PLACES_FILE,
    REACH_KM,
    REGIONS_FILE,
    cities_table,
    is_major,
    nearest,
    pick_cities,
    places_table,
    read_places,
    read_regions,
)

# how far people are sent, reported for these distances in km
REPORTED_KM = [25, 50, 100, 200, 300]


def fetch(name: str, directory: Path) -> Path:
    path = directory / name
    if not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        context = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(GEONAMES_URL + name, context=context) as response:
            path.write_bytes(response.read())
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Pick the forecast cities.")
    parser.add_argument("--geonames", type=Path, default=Path("data/geonames"))
    parser.add_argument("--out", type=Path, default=Path("models"))
    parser.add_argument("--results", type=Path, default=Path("results/live/cities.json"))
    args = parser.parse_args()

    archive = fetch(f"{PLACES_FILE}.zip", args.geonames)
    regions_path = fetch(REGIONS_FILE, args.geonames)
    with zipfile.ZipFile(archive) as opened:
        opened.extract(f"{PLACES_FILE}.txt", args.geonames)
    downloaded = datetime.fromtimestamp(archive.stat().st_mtime, UTC)
    source = f"GeoNames {PLACES_FILE} (geonames.org, CC BY 4.0), downloaded {downloaded:%Y-%m-%d}"

    places = read_places(args.geonames / f"{PLACES_FILE}.txt", read_regions(regions_path))
    picked = pick_cities(places)
    cities = places.take(picked)
    city, km = nearest(places.latitude, places.longitude, cities.latitude, cities.longitude)
    if not (km[picked] == 0).all() or km.max() > REACH_KM:
        raise ValueError("a place is not sent to the forecast city it should be")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "cities.json").write_text(json.dumps(cities_table(cities, source), indent=1) + "\n")
    table = places_table(places, city, km, source)
    (args.out / "places.json").write_text(
        json.dumps(table, ensure_ascii=False, separators=(",", ":")) + "\n"
    )

    people = places.population.astype(np.float64)
    report = {
        "source": source,
        "places": len(places),
        "cities": len(cities),
        "major_cities": int(is_major(places).sum()),
        "towns_added_within_reach": len(cities) - int(is_major(places).sum()),
        "smaller_capitals": int(
            ((cities.code == CAPITAL) & (cities.population < MAJOR_POPULATION)).sum()
        ),
        "median_km": float(np.median(km)),
        "share_of_places_within_km": {
            str(limit): float((km <= limit).mean()) for limit in REPORTED_KM
        },
        "share_of_people_within_km": {
            str(limit): float(people[km <= limit].sum() / people.sum()) for limit in REPORTED_KM
        },
        "farthest": [
            {
                "place": f"{places.name[i]}, {places.country[i]}",
                "city": f"{cities.name[city[i]]}, {cities.country[city[i]]}",
                "km": round(float(km[i])),
            }
            for i in np.argsort(-km)[:5]
        ],
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
