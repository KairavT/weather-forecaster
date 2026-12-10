"""Conservative regridding from a fine latitude-longitude grid to the model's coarse one, and
reading a grid at scattered places.

Each coarse cell becomes the area-weighted average of the fine cells it overlaps, with every
fine cell counted by the share of its area that falls inside. WeatherBench 2 made the 64 x 32
copy of ERA5 the stepper trained on this way, so live data regridded the same way looks like
the training data.

Latitude and longitude are handled one after the other. The area of a strip between two
latitudes is proportional to the difference of their sines, so latitude overlaps are measured
in sines. Longitude wraps around the globe, so an overlap can cross the 0 and 360 degree line.
"""

from __future__ import annotations

import numpy as np


def latitude_edges(latitude: np.ndarray) -> np.ndarray:
    """Cell edges for ascending latitudes in degrees: halfway between rows, and the poles."""
    middle = (latitude[1:] + latitude[:-1]) / 2
    return np.concatenate([[-90.0], middle, [90.0]])


def longitude_edges(longitude: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """West and east edges of each cell for ascending longitudes that go once round the globe."""
    following = np.append(longitude[1:], longitude[0] + 360)
    east = (longitude + following) / 2
    west = np.append(east[-1] - 360, east[:-1])
    return west, east


def latitude_weights(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """(target, source) matrix: the share of each target row's area that each source row covers.

    Both latitude axes are ascending, in degrees. Each row of the result sums to 1.
    """
    source_edges = np.sin(np.deg2rad(latitude_edges(source)))
    target_edges = np.sin(np.deg2rad(latitude_edges(target)))
    upper = np.minimum(target_edges[1:, None], source_edges[None, 1:])
    lower = np.maximum(target_edges[:-1, None], source_edges[None, :-1])
    overlap = np.maximum(upper - lower, 0)
    return overlap / overlap.sum(axis=1, keepdims=True)


def longitude_weights(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """(target, source) matrix: the share of each target column that each source column covers.

    Both longitude axes are ascending and go once round the globe. Each row sums to 1.
    """
    source_west, source_east = longitude_edges(source)
    target_west, target_east = longitude_edges(target)
    overlap = np.zeros((len(target), len(source)))
    # a cell near 0 or 360 degrees can overlap a copy of another cell one turn away
    for turn in (-360.0, 0.0, 360.0):
        upper = np.minimum(target_east[:, None], source_east[None, :] + turn)
        lower = np.maximum(target_west[:, None], source_west[None, :] + turn)
        overlap += np.maximum(upper - lower, 0)
    return overlap / overlap.sum(axis=1, keepdims=True)


class Regridder:
    """Regrids fields from one latitude-longitude grid to another, conserving area averages.

    The source grid may list its latitudes from north to south and its longitudes from -180,
    as forecast centres often do. Fields are reordered to ascending latitude and longitude
    from 0 to 360 before they are averaged.
    """

    def __init__(
        self,
        source_latitude: np.ndarray,
        source_longitude: np.ndarray,
        target_latitude: np.ndarray,
        target_longitude: np.ndarray,
    ):
        if np.any(np.diff(target_latitude) <= 0) or np.any(np.diff(target_longitude) <= 0):
            raise ValueError("the target grid must be in ascending order")
        source_longitude = np.mod(source_longitude, 360)
        self.latitude_order = np.argsort(source_latitude)
        self.longitude_order = np.argsort(source_longitude)
        self.latitude = latitude_weights(
            np.asarray(source_latitude, dtype=np.float64)[self.latitude_order], target_latitude
        )
        self.longitude = longitude_weights(
            source_longitude.astype(np.float64)[self.longitude_order], target_longitude
        )

    def __call__(self, field: np.ndarray) -> np.ndarray:
        """(..., source latitude, source longitude) to (..., target latitude, target longitude)."""
        field = np.asarray(field, dtype=np.float64)
        field = field[..., self.latitude_order, :][..., self.longitude_order]
        return self.latitude @ field @ self.longitude.T


class Points:
    """Reads fields at scattered places, blending the four grid points around each one.

    The blend is bilinear in latitude and longitude. Longitude wraps around the globe, and a
    place beyond the outermost row of latitudes takes that row. Like Regridder, the grid may
    list its latitudes from north to south and its longitudes from -180.
    """

    def __init__(
        self,
        grid_latitude: np.ndarray,
        grid_longitude: np.ndarray,
        latitude: np.ndarray,
        longitude: np.ndarray,
    ):
        grid_longitude = np.mod(np.asarray(grid_longitude, dtype=np.float64), 360)
        latitude_order = np.argsort(grid_latitude)
        longitude_order = np.argsort(grid_longitude)
        rows = np.asarray(grid_latitude, dtype=np.float64)[latitude_order]
        columns = grid_longitude[longitude_order]

        latitude = np.clip(np.asarray(latitude, dtype=np.float64), rows[0], rows[-1])
        south = np.clip(np.searchsorted(rows, latitude, side="right") - 1, 0, len(rows) - 2)
        north_share = (latitude - rows[south]) / (rows[south + 1] - rows[south])

        # a place west of the first column sits between the last column and the first, one
        # turn later
        longitude = np.mod(np.asarray(longitude, dtype=np.float64), 360)
        longitude = np.where(longitude < columns[0], longitude + 360, longitude)
        around = np.append(columns, columns[0] + 360)
        west = np.clip(np.searchsorted(around, longitude, side="right") - 1, 0, len(columns) - 1)
        east_share = (longitude - around[west]) / (around[west + 1] - around[west])
        east = (west + 1) % len(columns)

        # (place, corner) positions in the grid's own order, and how much each corner counts
        self.rows = latitude_order[np.stack([south, south, south + 1, south + 1], axis=-1)]
        self.columns = longitude_order[np.stack([west, east, west, east], axis=-1)]
        self.weights = np.stack(
            [
                (1 - north_share) * (1 - east_share),
                (1 - north_share) * east_share,
                north_share * (1 - east_share),
                north_share * east_share,
            ],
            axis=-1,
        )

    def __call__(self, field: np.ndarray) -> np.ndarray:
        """(..., grid latitude, grid longitude) to (..., place)."""
        corners = np.asarray(field)[..., self.rows, self.columns]
        return (corners * self.weights).sum(axis=-1)
