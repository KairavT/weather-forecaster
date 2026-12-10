import numpy as np
import pytest

from weather_forecaster.cities import (
    EARTH_RADIUS_KM,
    cities_table,
    city_and_area,
    distance_km,
    is_major,
    nearest,
    pick_cities,
    places_table,
    read_places,
    read_regions,
    search_key,
)
from weather_forecaster.regrid import Points, Regridder

# name, ascii name, latitude, longitude, feature code, country, region code, population, timezone
ROWS = [
    ("Toronto", "Toronto", 43.70011, -79.4163, "PPLA", "CA", "08", 2794356, "America/Toronto"),
    ("Montréal", "Montreal", 45.50884, -73.58781, "PPL", "CA", "10", 1762949, "America/Toronto"),
    ("Ottawa", "Ottawa", 45.41117, -75.69812, "PPLC", "CA", "08", 1017449, "America/Toronto"),
    ("Waterloo", "Waterloo", 43.4668, -80.51639, "PPL", "CA", "08", 104986, "America/Toronto"),
    ("Łódź", "Lodz", 51.75, 19.46667, "PPLA", "PL", "74", 768755, "Europe/Warsaw"),
    ("Kowloon", "Kowloon", 22.31667, 114.18333, "PPLX", "HK", "", 2232339, "Asia/Hong_Kong"),
    ("Vaduz", "Vaduz", 47.14151, 9.52154, "PPLC", "LI", "11", 5197, "Europe/Vaduz"),
    ("Old Town", "Old Town", 10.0, 10.0, "PPLH", "XX", "", 900000, "UTC"),
]
REGIONS = [("CA.08", "Ontario"), ("CA.10", "Quebec"), ("PL.74", "Łódź Voivodeship")]


@pytest.fixture
def places(tmp_path):
    cities = tmp_path / "cities15000.txt"
    lines = []
    for i, (name, ascii_name, lat, lon, code, country, region, people, zone) in enumerate(ROWS):
        row = [str(i), name, ascii_name, "", str(lat), str(lon), "P", code, country, "", region]
        row += ["", "", "", str(people), "", "100", zone, "2026-01-01"]
        lines.append("\t".join(row))
    cities.write_text("\n".join(lines) + "\n", encoding="utf-8")
    regions = tmp_path / "admin1CodesASCII.txt"
    regions.write_text(
        "".join(f"{code}\t{name}\t{name}\t1\n" for code, name in REGIONS), encoding="utf-8"
    )
    return read_places(cities, read_regions(regions))


def test_places_come_biggest_first_without_the_ones_nobody_lives_in(places):
    assert list(places.name) == [
        "Toronto",
        "Kowloon",
        "Montréal",
        "Ottawa",
        "Łódź",
        "Waterloo",
        "Vaduz",
    ]
    assert places.region[0] == "Ontario" and places.region[1] == ""
    assert places.timezone[4] == "Europe/Warsaw"


def test_major_cities_are_big_cities_and_capitals_but_not_parts_of_cities(places):
    major = places.name[is_major(places)]
    assert list(major) == ["Toronto", "Montréal", "Ottawa", "Łódź", "Vaduz"]


def test_towns_far_from_every_major_city_get_a_forecast_too(places):
    assert list(places.name[pick_cities(places)]) == list(places.name[is_major(places)])
    # Waterloo is 94 km from Toronto, and Kowloon is only a part of a city
    picked = list(places.name[pick_cities(places, reach_km=50)])
    assert picked == ["Toronto", "Montréal", "Ottawa", "Łódź", "Waterloo", "Vaduz"]


def test_distances_on_the_globe():
    assert distance_km(0.0, 0.0, 0.0, 90.0) == pytest.approx(np.pi / 2 * EARTH_RADIUS_KM)
    assert distance_km(0.0, 179.0, 0.0, -179.0) == pytest.approx(
        2 / 360 * 2 * np.pi * EARTH_RADIUS_KM
    )
    # Toronto to Ottawa is about 350 km
    assert distance_km(43.70011, -79.4163, 45.41117, -75.69812) == pytest.approx(352, abs=2)


def test_every_place_goes_to_its_nearest_city(places):
    cities = places.take(np.flatnonzero(is_major(places)))
    city, km = nearest(places.latitude, places.longitude, cities.latitude, cities.longitude, 3)
    sent = dict(zip(places.name, cities.name[city], strict=True))
    assert sent["Waterloo"] == "Toronto" and sent["Toronto"] == "Toronto"
    # a part of a city is not a forecast city itself, so it goes to the nearest one
    assert sent["Kowloon"] == "Łódź"
    assert km[list(places.name).index("Toronto")] == 0
    assert km[list(places.name).index("Waterloo")] == pytest.approx(94, abs=2)


def test_search_keys_drop_accents_and_case():
    assert search_key("Montréal") == "montreal"
    assert search_key("São Paulo") == "sao paulo"
    # some letters are not an accent on another letter, so the ASCII name is still needed
    assert search_key("Łódź") == "łodz"


def test_places_table_keeps_other_spellings_only_when_needed(places):
    city = np.zeros(len(places), dtype=np.int64)
    table = places_table(places, city, np.full(len(places), 12.4), "test")
    rows = {row[0]: row for row in table["places"]}
    assert rows["Montréal"][1] == "" and rows["Łódź"][1] == "Lodz"
    assert rows["Waterloo"] == ["Waterloo", "", "Ontario", "CA", 0, 12]
    assert len(table["columns"]) == len(rows["Toronto"])


def test_cities_table_keeps_what_the_forecast_needs(places):
    table = cities_table(places.take(np.array([0])), "test")
    assert table["cities"] == [
        {
            "name": "Toronto",
            "region": "Ontario",
            "country": "CA",
            "latitude": 43.70011,
            "longitude": -79.4163,
            "population": 2794356,
            "timezone": "America/Toronto",
        }
    ]


def test_a_city_on_a_warm_spot_is_warmer_than_the_area_around_it():
    fine_lat, fine_lon = np.linspace(-90, 90, 73), np.arange(0, 360, 2.5)
    coarse_lat, coarse_lon = np.arange(-87.1875, 90, 5.625), np.arange(0, 360, 5.625)
    field = np.full((2, len(fine_lat), len(fine_lon)), 280.0)
    field[:, 52, 40] += 5  # a warm spot at 40 N, 100 E
    latitude, longitude = np.array([40.0, -30.0]), np.array([100.0, 200.0])
    city, area = city_and_area(
        field,
        Points(fine_lat, fine_lon, latitude, longitude),
        Regridder(fine_lat, fine_lon, coarse_lat, coarse_lon),
        Points(coarse_lat, coarse_lon, latitude, longitude),
    )
    np.testing.assert_allclose(city, [[285.0, 280.0], [285.0, 280.0]])
    # the grid spreads the warm spot over a much bigger area
    assert 280 < area[0, 0] < 282
    np.testing.assert_allclose(area[:, 1], 280.0)
