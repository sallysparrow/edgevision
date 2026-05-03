"""Tests for point-in-polygon and zone checking."""
import pytest
from src.algorithms.geometry.zones import point_in_polygon, find_zone_for_point


class TestPointInPolygon:
    def test_inside_square(self):
        square = [(0, 0), (1, 0), (1, 1), (0, 1)]
        assert point_in_polygon(0.5, 0.5, square) is True

    def test_outside_square(self):
        square = [(0, 0), (1, 0), (1, 1), (0, 1)]
        assert point_in_polygon(2.0, 2.0, square) is False

    def test_concave_polygon_inside(self):
        l_shape = [(0, 0), (0.5, 0), (0.5, 0.5),
                   (1, 0.5), (1, 1), (0, 1)]
        assert point_in_polygon(0.25, 0.75, l_shape) is True

    def test_concave_polygon_outside_cavity(self):
        l_shape = [(0, 0), (0.5, 0), (0.5, 0.5),
                   (1, 0.5), (1, 1), (0, 1)]
        assert point_in_polygon(0.75, 0.25, l_shape) is False

    def test_too_few_points(self):
        assert point_in_polygon(0.5, 0.5, [(0, 0), (1, 1)]) is False

    def test_on_negative_coords(self):
        square = [(0, 0), (1, 0), (1, 1), (0, 1)]
        assert point_in_polygon(-0.1, -0.1, square) is False

    def test_triangle(self):
        tri = [(0, 0), (1, 0), (0.5, 1)]
        assert point_in_polygon(0.5, 0.3, tri) is True
        assert point_in_polygon(0.9, 0.9, tri) is False


class TestFindZone:
    def test_finds_correct_zone(self):
        zones = [
            {"zone_id": "left", "points": [(0, 0), (0.5, 0), (0.5, 1), (0, 1)]},
            {"zone_id": "right", "points": [(0.5, 0), (1, 0), (1, 1), (0.5, 1)]},
        ]
        assert find_zone_for_point(0.25, 0.5, zones) == "left"
        assert find_zone_for_point(0.75, 0.5, zones) == "right"

    def test_returns_none_outside(self):
        zones = [{"zone_id": "a", "points": [(0, 0), (0.5, 0), (0.5, 0.5), (0, 0.5)]}]
        assert find_zone_for_point(0.8, 0.8, zones) is None
