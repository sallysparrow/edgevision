"""Tests for IoU computation and Non-Maximum Suppression."""
import pytest
from src.models import BBox
from src.algorithms.detection.nms import compute_iou, non_maximum_suppression


class TestIoU:
    def test_identical_boxes(self):
        a = BBox(0, 0, 100, 100, 0.9, 0, "person")
        assert abs(compute_iou(a, a) - 1.0) < 1e-6

    def test_no_overlap(self):
        a = BBox(0, 0, 50, 50, 0.9, 0, "person")
        b = BBox(100, 100, 200, 200, 0.9, 0, "person")
        assert compute_iou(a, b) == 0.0

    def test_partial_overlap(self):
        a = BBox(0, 0, 100, 100, 0.9, 0, "person")
        b = BBox(50, 50, 150, 150, 0.9, 0, "person")
        expected = 2500 / 17500  # 50*50 / (10000+10000-2500)
        assert abs(compute_iou(a, b) - expected) < 1e-4

    def test_zero_area_box(self):
        a = BBox(0, 0, 100, 100, 0.9, 0, "person")
        b = BBox(0, 0, 0, 100, 0.9, 0, "person")
        assert compute_iou(a, b) == 0.0

    def test_contained_box(self):
        outer = BBox(0, 0, 100, 100, 0.9, 0, "person")
        inner = BBox(25, 25, 75, 75, 0.9, 0, "person")
        expected = 2500 / 10000
        assert abs(compute_iou(outer, inner) - expected) < 1e-4

    def test_touching_edges(self):
        a = BBox(0, 0, 50, 50, 0.9, 0, "person")
        b = BBox(50, 0, 100, 50, 0.9, 0, "person")
        assert compute_iou(a, b) == 0.0


class TestNMS:
    def test_empty_input(self):
        assert non_maximum_suppression([]) == []

    def test_single_detection(self):
        dets = [BBox(0, 0, 100, 100, 0.9, 0, "person")]
        assert len(non_maximum_suppression(dets)) == 1

    def test_overlapping_suppressed(self):
        dets = [
            BBox(10, 10, 110, 110, 0.9, 0, "person"),
            BBox(15, 15, 115, 115, 0.7, 0, "person"),
        ]
        result = non_maximum_suppression(dets, 0.45)
        assert len(result) == 1
        assert result[0].confidence == 0.9

    def test_non_overlapping_kept(self):
        dets = [
            BBox(0, 0, 50, 50, 0.8, 0, "person"),
            BBox(200, 200, 250, 250, 0.6, 0, "person"),
        ]
        assert len(non_maximum_suppression(dets, 0.45)) == 2

    def test_three_boxes_cluster(self):
        dets = [
            BBox(0, 0, 100, 100, 0.95, 0, "person"),
            BBox(5, 5, 105, 105, 0.90, 0, "person"),
            BBox(10, 10, 110, 110, 0.85, 0, "person"),
        ]
        result = non_maximum_suppression(dets, 0.45)
        assert len(result) == 1
        assert result[0].confidence == 0.95
