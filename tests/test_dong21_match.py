"""Dong et al. 2021, Appendix A: two concrete MC matching equations.

Only the three cells used in each equation are assumed known here; the other
five are allowed to be unknown. This is a local test, not a full Figure 8 trail.
Run without STP: python3 -m unittest discover -s stp_skinny/tests -v
"""

from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lin_rules import column_gamma, match_equations


class Dong21MatchingTest(unittest.TestCase):
    def test_two_matching_equations(self):
        # Positions are row-major. The paper's equations are:
        # Z12[4] ^ Z12[8] = X13[8]
        # Z12[1] ^ Z12[9] = X13[13].
        cases = (
            ([1, 0, 0, 1], [1, 1, 0, 1],
             {('x', 1), ('x', 2), ('y', 2)}),
            ([0, 1, 0, 1], [1, 1, 1, 0],
             {('x', 0), ('x', 2), ('y', 3)}),
        )
        for x_white, y_white, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(column_gamma(x_white, y_white), 1)
                self.assertEqual([set(e) for e in match_equations(x_white, y_white)],
                                 [expected])
                # Independent oracle: enumerate all 16 inputs of the actual MC
                # column, then project onto the known cells. Exactly the even
                # parity triples must occur, regardless of the unknown cells.
                seen = set()
                for a, b, c, d in product((0, 1), repeat=4):
                    x = (a, b, c, d)
                    y = (a ^ c ^ d, a, b ^ c, a ^ c)
                    seen.add(tuple((x if side == 'x' else y)[i]
                                   for side, i in sorted(expected)))
                even = {v for v in product((0, 1), repeat=3) if sum(v) % 2 == 0}
                self.assertEqual(seen, even)


if __name__ == '__main__':
    unittest.main()
