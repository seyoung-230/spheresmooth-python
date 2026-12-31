"""Regression for the exported native spherical geodesic functions."""
import unittest

import numpy as np

from spheresmooth import geodesic, geodesic_lower


def angle(a, b):
    return np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))


class TestAntipodalGeodesic(unittest.TestCase):
    def test_preserves_both_antipodal_endpoints(self):
        for start in (np.array([1., 0., 0.]), np.array([-1., 2., -2.]) / 3):
            with self.subTest(start=start):
                np.testing.assert_array_equal(geodesic_lower(2., start, -start, 2., 6.), start)
                np.testing.assert_array_equal(geodesic_lower(6., start, -start, 2., 6.), -start)

    def test_vectorized_antipodal_arc_is_unit_and_constant_speed(self):
        start = np.array([2., -2., 1.]) / 3
        fractions = np.array([0., .25, .5, .75, 1.])
        points = geodesic(fractions, start, -start, 0., 1.)
        np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1., atol=1e-14)
        np.testing.assert_allclose([angle(start, q) for q in points], np.pi * fractions,
                                   atol=1e-14)
        np.testing.assert_allclose([angle(a, b) for a, b in zip(points, points[1:])],
                                   np.pi / 4, atol=1e-14)
        np.testing.assert_array_equal(points, geodesic(fractions, start, -start, 0., 1.))

    def test_coincident_and_ordinary_cases(self):
        p = np.array([1., 0., 0.])
        times = np.array([0., .25, .75, 1.])
        np.testing.assert_array_equal(geodesic(times, p, p, 0., 1.), np.tile(p, (len(times), 1)))
        q = np.array([0., 1., 0.])
        theta = np.pi / 2 * times
        expected = np.column_stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)))
        np.testing.assert_allclose(geodesic(times, p, q, 0., 1.), expected, atol=1e-14)

    def test_nearly_antipodal_arc_uses_the_given_plane(self):
        p = np.array([1., 0., 0.])
        theta = np.pi - .001
        q = np.array([np.cos(theta), 0., np.sin(theta)])
        observed = geodesic_lower(.5, p, q, 0., 1.)
        np.testing.assert_allclose(observed, [np.cos(theta / 2), 0., np.sin(theta / 2)],
                                   atol=2e-14)


if __name__ == "__main__":
    unittest.main()
