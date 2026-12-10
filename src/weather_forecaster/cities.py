"""Forecasts for cities: the places people can look up, and the major cities they are sent to.

People look up their own town among the GeoNames places with more than 15,000 people. The
forecast they get is for the nearest forecast city: every city with at least 500,000 people,
every capital, and, where those are more than 300 km away, the biggest town around. The
stepper's grid is 5.625 degrees wide, so naming a big city near them is more honest than
pretending to forecast their street.

The stepper forecasts the average over an area hundreds of kilometres across. A city in that
area can be usually warmer or colder than the area as a whole: higher up, on a coast, in a
valley. So each city's temperature gets its usual difference from its area added, for the week
of the year and the time of day, measured on ERA5's 0.25 degree grid (scripts/city_climate.py).
"""

from __future__ import annotations

import csv
import json
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from weather_forecaster import baselines
from weather_forecaster.regrid import Points, Regridder

GEONAMES_URL = "https://download.geonames.org/export/dump/"
PLACES_FILE = "cities15000"  # every place with more than 15,000 people, and every capital
REGIONS_FILE = "admin1CodesASCII.txt"
MAJOR_POPULATION = 500_000
# no place is farther than this from its forecast city
REACH_KM = 300.0
# historical, abandoned and destroyed places, which nobody lives in now
GONE = {"PPLH", "PPLQ", "PPLW", "PPLCH"}
# parts of a bigger city, like Kowloon: people can look them up, but they are not cities
PART = "PPLX"
CAPITAL = "PPLC"
EARTH_RADIUS_KM = 6371.0
# the usual temperatures are kept at these hours of the day, which are the forecast's
HOURS = [0, 6, 12, 18]


@dataclass
class Places:
    """GeoNames places, biggest first."""

    name: np.ndarray
    ascii_name: np.ndarray
    region: np.ndarray  # state, province or other first-level division, "" if unknown
    country: np.ndarray  # ISO 3166 two-letter code
    latitude: np.ndarray
    longitude: np.ndarray
    population: np.ndarray
    code: np.ndarray  # GeoNames feature code, like PPLC for a capital
    timezone: np.ndarray

    def __len__(self) -> int:
        return len(self.name)

    def take(self, index: np.ndarray) -> Places:
        return Places(*(getattr(self, field)[index] for field in self.__dataclass_fields__))


def read_regions(path: Path) -> dict[str, str]:
    """Region names by country and region code, like "CA.08" -> "Ontario"."""
    regions = {}
    for row in csv.reader(path.open(encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE):
        regions[row[0]] = row[1]
    return regions


def read_places(path: Path, regions: dict[str, str]) -> Places:
    """Read a GeoNames cities file, leaving out places nobody lives in, biggest first."""
    rows = []
    for row in csv.reader(path.open(encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE):
        if row[7] in GONE:
            continue
        rows.append(
            (
                row[1],
                row[2],
                regions.get(f"{row[8]}.{row[10]}", ""),
                row[8],
                float(row[4]),
                float(row[5]),
                int(row[14] or 0),
                row[7],
                row[17],
            )
        )
    # biggest first, and in a fixed order among places of the same size
    rows.sort(key=lambda row: (-row[6], row[0], row[3], row[4], row[5]))
    columns = list(zip(*rows, strict=True))
    return Places(
        *(np.array(column) for column in columns[:4]),
        np.array(columns[4], dtype=np.float64),
        np.array(columns[5], dtype=np.float64),
        np.array(columns[6], dtype=np.int64),
        np.array(columns[7]),
        np.array(columns[8]),
    )


def is_major(places: Places) -> np.ndarray:
    """Which places get a forecast: every city of at least MAJOR_POPULATION, and capitals."""
    big = (places.population >= MAJOR_POPULATION) & (places.code != PART)
    return big | (places.code == CAPITAL)


def distance_km(
    latitude: np.ndarray,
    longitude: np.ndarray,
    other_latitude: np.ndarray,
    other_longitude: np.ndarray,
) -> np.ndarray:
    """Great-circle distance on a round Earth, broadcasting like numpy."""
    phi, other_phi = np.deg2rad(latitude), np.deg2rad(other_latitude)
    half_dphi = (other_phi - phi) / 2
    half_dlambda = np.deg2rad(np.asarray(other_longitude) - np.asarray(longitude)) / 2
    a = np.sin(half_dphi) ** 2 + np.cos(phi) * np.cos(other_phi) * np.sin(half_dlambda) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def nearest(
    latitude: np.ndarray,
    longitude: np.ndarray,
    city_latitude: np.ndarray,
    city_longitude: np.ndarray,
    chunk: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """For each place, the index of the nearest city and how far away it is in km."""
    index = np.empty(len(latitude), dtype=np.int64)
    km = np.empty(len(latitude))
    for start in range(0, len(latitude), chunk):
        part = slice(start, start + chunk)
        distances = distance_km(
            latitude[part, None], longitude[part, None], city_latitude[None], city_longitude[None]
        )
        index[part] = distances.argmin(axis=1)
        km[part] = distances[np.arange(len(distances)), index[part]]
    return index, km


def pick_cities(places: Places, reach_km: float = REACH_KM) -> np.ndarray:
    """Indexes of the forecast cities among places, which come biggest first.

    These are the major cities and, going from the biggest place down, every place farther than
    reach_km from all the cities picked so far, so that no place is farther than that from one.
    Parts of a city are never picked.
    """
    picked = list(np.flatnonzero(is_major(places)))
    _, km = nearest(
        places.latitude, places.longitude, places.latitude[picked], places.longitude[picked]
    )
    for i in range(len(places)):
        if km[i] > reach_km and places.code[i] != PART:
            picked.append(i)
            km = np.minimum(
                km,
                distance_km(
                    places.latitude, places.longitude, places.latitude[i], places.longitude[i]
                ),
            )
    return np.array(sorted(picked), dtype=np.int64)


def search_key(name: str) -> str:
    """A name the way people type it: lower case and without accents, so "Montréal" is "montreal".

    The page normalizes what people type the same way.
    """
    decomposed = unicodedata.normalize("NFD", name)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).lower()


def places_table(places: Places, city: np.ndarray, km: np.ndarray, source: str) -> dict:
    """The places people can look up, for the page, biggest first.

    Each row is [name, other spelling, region, country, city, km]: the other spelling is
    GeoNames' ASCII name when typing it would not already find the place, city indexes the
    forecast cities, and km is how far away that city is.
    """
    rows = []
    for i in range(len(places)):
        ascii_name = str(places.ascii_name[i])
        other = ascii_name if search_key(ascii_name) != search_key(str(places.name[i])) else ""
        rows.append(
            [
                str(places.name[i]),
                other,
                str(places.region[i]),
                str(places.country[i]),
                int(city[i]),
                round(float(km[i])),
            ]
        )
    return {
        "source": source,
        "columns": ["name", "other spelling", "region", "country", "city", "km"],
        "places": rows,
    }


def cities_table(cities: Places, source: str) -> dict:
    """The forecast cities, in the order the other files index them."""
    return {
        "source": source,
        "cities": [
            {
                "name": str(cities.name[i]),
                "region": str(cities.region[i]),
                "country": str(cities.country[i]),
                "latitude": float(cities.latitude[i]),
                "longitude": float(cities.longitude[i]),
                "population": int(cities.population[i]),
                "timezone": str(cities.timezone[i]),
            }
            for i in range(len(cities))
        ],
    }


def city_and_area(
    field: np.ndarray, city: Points, regridder: Regridder, area: Points
) -> tuple[np.ndarray, np.ndarray]:
    """A fine field read at the cities, and the same field as the stepper's grid sees it there.

    city reads the fine grid at the cities, regridder takes the fine grid to the stepper's, the
    way the training data was made, and area reads the stepper's grid at the cities. Both
    results are (..., city).
    """
    return city(field), area(regridder(field))


@dataclass
class Cities:
    """The forecast cities with their usual temperatures, as models/ keeps them.

    usual is the city's own usual temperature in kelvin, and area_usual the usual temperature of
    the stepper's grid at the city, both (week, hour, city) with weeks indexed by ISO week and
    hours as in HOURS.
    """

    cities: list[dict]
    latitude: np.ndarray
    longitude: np.ndarray
    usual: np.ndarray
    area_usual: np.ndarray


def load_cities(directory: Path) -> Cities:
    """Load models/cities.json and models/city_climate.npz."""
    cities = json.loads((directory / "cities.json").read_text())["cities"]
    with np.load(directory / "city_climate.npz") as saved:
        if list(saved["hours"]) != HOURS:
            raise ValueError("city_climate.npz keeps other hours of the day")
        usual, area_usual = saved["usual"], saved["area_usual"]
    if usual.shape[-1] != len(cities) or area_usual.shape != usual.shape:
        raise ValueError("city_climate.npz was made for another list of cities")
    return Cities(
        cities,
        np.array([city["latitude"] for city in cities]),
        np.array([city["longitude"] for city in cities]),
        usual,
        area_usual,
    )


def wind(u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Speed in km/h and the direction the wind blows from, in degrees clockwise from north."""
    speed = np.hypot(u, v) * 3.6
    direction = np.mod(270 - np.rad2deg(np.arctan2(v, u)), 360)
    return speed, direction


def city_forecasts(
    cities: Cities,
    grid_latitude: np.ndarray,
    grid_longitude: np.ndarray,
    channels: list[str],
    steps: np.ndarray,
    start: np.datetime64,
    step_hours: int,
) -> dict:
    """Every city's forecast, for the page.

    steps is the forecast, (step, channel, latitude, longitude), with step k valid
    (k + 1) * step_hours after start. Temperatures are in degrees Celsius, wind in km/h and the
    direction it blows from, and sea-level pressure in hPa.
    """
    valid = np.datetime64(start, "h") + np.timedelta64(step_hours, "h") * np.arange(
        1, len(steps) + 1
    )
    hours = (valid - valid.astype("datetime64[D]")).astype(np.int64)
    if not set(hours) <= set(HOURS):
        raise ValueError("the forecast reaches hours of the day without usual temperatures")
    week, hour = baselines.iso_week(valid), np.searchsorted(HOURS, hours)
    points = Points(grid_latitude, grid_longitude, cities.latitude, cities.longitude)

    def at(channel: str) -> np.ndarray:
        return points(steps[:, channels.index(channel)])  # (step, city)

    usual = cities.usual[week, hour]
    temperature = at("2m_temperature") + usual - cities.area_usual[week, hour]
    speed, direction = wind(at("10m_u_component_of_wind"), at("10m_v_component_of_wind"))
    direction = np.mod(np.round(direction), 360)  # so north is never 360
    pressure = at("mean_sea_level_pressure") / 100
    if not all(np.isfinite(values).all() for values in (temperature, usual, speed, pressure)):
        raise ValueError("a city forecast has missing values")

    def rounded(values: np.ndarray, decimals: int) -> list:
        values = np.round(np.asarray(values, dtype=np.float64), decimals)
        return values.astype(int).tolist() if decimals == 0 else values.tolist()

    forecasts = []
    for c, city in enumerate(cities.cities):
        forecasts.append(
            {
                "name": city["name"],
                "region": city["region"],
                "country": city["country"],
                "timezone": city["timezone"],
                "temperature": rounded(temperature[:, c] - 273.15, 1),
                "usual": rounded(usual[:, c] - 273.15, 1),
                "wind": rounded(speed[:, c], 0),
                "from": rounded(direction[:, c], 0),
                "pressure": rounded(pressure[:, c], 0),
            }
        )
    return {"start": str(np.datetime64(start, "h")), "step_hours": step_hours, "cities": forecasts}
