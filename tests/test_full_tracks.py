import unittest

import numpy as np

from evals.full_tracks import associate, clean, links, stitch


class FullTracks(unittest.TestCase):
    def test_bottle_seam_and_partial_bottle_at_edge(self):
        rows = [
            [90, 765, 113, 240, 0.8],
            [15, 770, 233, 756, 0.69],
            [1026, 785, 54, 726, 0.62],
            [1035, 786, 45, 221, 0.35],
        ]
        self.assertEqual(len(clean("m1", rows)), 2)

    def test_lights_alone_cannot_confirm_a_drone(self):
        from evals.full_tracks import combine_drone

        lamps = [[100, 100, 56, 28, 0.5]]
        weak = clean("d0", combine_drone([], lamps))
        supported = clean("d0", combine_drone([[101, 100, 55, 28, 0.66]], lamps))
        self.assertEqual(associate([weak] * 10, "d0"), {})
        self.assertEqual(len(associate([supported] * 10, "d0")), 1)

    def test_tile_repeats_and_nearby_cars(self):
        boxes = [
            [12, 10, 30, 16, 0.95],
            [14, 11, 30, 17, 0.91],
            [15, 12, 20, 10, 0.81],
            [46, 10, 33, 17, 0.66],
        ]
        self.assertEqual(len(clean("p0", boxes)), 2)

    def test_two_directions_and_missing_frame(self):
        frames = []
        for n in range(20):
            rows = [[10 + 2 * n, 80, 18, 12, 0.8], [120 - 2 * n, 80, 18, 12, 0.7]]
            if n == 9:
                rows.pop(0)
            frames.append(np.array(rows[:: (-1 if n % 2 else 1)]))
        forward = associate(frames, "p0")
        backward = associate(frames, "p0", reverse=True)
        self.assertEqual(links(forward), links(backward))
        self.assertEqual(sorted(map(len, forward.values())), [19, 20])
        for track in forward.values():
            xs = [frames[n][j][0] for n, j in track]
            self.assertTrue(all(np.diff(xs) > 0) or all(np.diff(xs) < 0))

    def test_cuts_clear_history(self):
        frames = [np.array([[20, 10, 25, 14, 0.92]]) for n in range(20)]
        for reverse in (False, True):
            tracks = associate(frames, "p0", {10}, reverse)
            self.assertEqual(len(tracks), 2)
            self.assertEqual(stitch(tracks, frames, {10}, 30)[1], 0)

    def test_disjoint_gap_can_be_joined_but_not_double_counted(self):
        frames = [np.array([[n, 10, 25, 14, 0.92]]) for n in range(44)]
        segments = {
            i: [(j, 0) for j in range(start, start + 8)]
            for i, start in enumerate([0, 18, 36])
        }
        tracks, joined = stitch(segments, frames, [], 22)
        self.assertEqual(joined, 2)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(len(set(tracks[0])), 24)
