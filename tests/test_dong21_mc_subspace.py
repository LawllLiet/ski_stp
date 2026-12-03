"""Replay the drawn Fig. 8 MC colors against the local subspace table.

This checks only individual MC columns. It does not select or validate the
ART colors, their equation constants, or the complete multi-round trail.
"""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mc_subspace_stp import column_states, OUTPUT_MASKS


class Dong21MCSubspaceTest(unittest.TestCase):
    def test_drawn_mc_columns_have_local_witnesses(self):
        path = Path(__file__).parent / 'fixtures/dong21_fig8.json'
        with path.open(encoding='utf-8') as source:
            paper = json.load(source)
        min_rank = {'B': 0, 'R': 0}
        for rnd in [*range(1, 12), *range(13, 22), 0]:
            forward = 1 <= rnd <= 11
            direction = 'forward' if forward else 'backward'
            z = paper['Z'][str(rnd)]
            nxt = paper['X'][str((rnd + 1) % 23)]
            source, target = (z, nxt) if forward else (nxt, z)
            for column in range(4):
                cells = [column + 4 * row for row in range(4)]
                ins = [source[i] for i in cells]
                outs = [target[i] for i in cells]
                white = tuple(int(c == 'W') for c in ins)
                expected_white = tuple(int(c == 'W') for c in outs)
                actual_white = tuple(int(any(white[i] for i in row))
                                     for row in OUTPUT_MASKS[direction])
                self.assertEqual(actual_white, expected_white, (rnd, column))
                for color in ('B', 'R'):
                    present = tuple(int(c in (color, 'G')) for c in ins)
                    expected = tuple(int(c in (color, 'G')) for c in outs)
                    ranks = {state.rank for state in column_states(direction)
                             if state.white == white and state.present == present
                             and state.output == expected}
                    self.assertTrue(ranks, (rnd, column, color, ins, outs))
                    min_rank[color] += min(ranks)
                    if (rnd, column, color) == (1, 3, 'R'):
                        self.assertEqual(ranks, {2})
        # This is the sum of separate per-column minima, not a global rank.
        self.assertEqual(min_rank, {'B': 0, 'R': 6})


if __name__ == '__main__':
    unittest.main()
