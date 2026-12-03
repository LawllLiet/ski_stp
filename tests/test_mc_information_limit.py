"""Demonstrate why MC colors alone cannot determine hidden constraint rank.

Single-bit words suffice: the same linear identities apply independently to
every bit of a SKINNY cell.  This test does not assume that the production
model is allowed to impose the extra equation; that is a modeling choice.
"""
from itertools import product
import unittest


def colors_for(states):
    """A coordinate is colored when it varies among the surviving states."""
    return tuple(int(len({state[i] for state in states}) > 1)
                 for i in range(len(states[0])))


class MCHiddenConstraintTest(unittest.TestCase):
    def test_same_input_output_colors_different_consumed_rank(self):
        # Initially a,c,d independently vary in q; b is fixed at zero.
        initial = [(a, 0, c, d) for a, c, d in product((0, 1), repeat=3)]
        # Both impose eta = a XOR c = 0; the second also fixes a XOR d.
        one = [s for s in initial if s[0] ^ s[2] == 0]
        two = [s for s in one if s[0] ^ s[3] == 0]

        def outputs(states):
            return [(a ^ c ^ d, a, b ^ c, a ^ c) for a, b, c, d in states]

        self.assertEqual(colors_for(one), colors_for(two))
        self.assertEqual(colors_for(one), (1, 0, 1, 1))
        self.assertEqual(colors_for(outputs(one)), colors_for(outputs(two)))
        self.assertEqual(colors_for(outputs(one)), (1, 1, 1, 0))
        # From 8 assignments to 4 or 2: one versus two independent bits lost.
        self.assertEqual((len(initial), len(one), len(two)), (8, 4, 2))


if __name__ == '__main__':
    unittest.main()
