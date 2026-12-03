"""Truth-assignment oracle for the table's *declared local gate semantics*.

This deliberately represents a condition by its surviving concrete one-bit
assignments, not by a linear basis or the production enumeration algorithm.
It verifies homogeneous color-component behavior under the model's assumption
of consistent constants, not the feasibility of a multi-round cipher trail.
"""

import itertools
import os
import sys
import unittest
from functools import lru_cache

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from mc_subspace_stp import column_states, OUTPUT_MASKS


def parity(value):
    return bin(value).count("1") % 2


def evaluate(mask, assignments):
    """Truth vector of a formal input expression over the surviving assignments."""
    return tuple(parity(mask & x) for x in assignments)


@lru_cache(maxsize=None)
def oracle(present, white, direction):
    if direction == "forward":
        triple, binary = (0, 2, 3), ((1, 2), (0, 2))
        outputs = ((0, 2, 3), (0,), (1, 2), (0, 2))
    else:
        triple, binary = (1, 2, 3), ((1, 3), (0, 3))
        outputs = ((1,), (1, 2, 3), (1, 3), (0, 3))

    active = sum(1 << i for i, p in enumerate(present) if p)
    initial = tuple(x for x in range(16) if not x & ~active)

    def branch(assignments, left, right, uses_white):
        yield assignments
        if uses_white:
            return
        left_values = evaluate(left, assignments)
        right_values = evaluate(right, assignments)
        zero = (0,) * len(assignments)
        if left_values == zero or right_values == zero or left_values == right_values:
            return

        # Cancel equal surviving original-component functions pairwise.
        # Two different nonzero Boolean functions are independent over GF(2).
        expression = left ^ right
        odd = set()
        for i in range(4):
            if expression & (1 << i):
                component = evaluate(1 << i, assignments)
                if component == zero:
                    continue
                if component in odd:
                    odd.remove(component)
                else:
                    odd.add(component)
        if len(odd) < 2 or evaluate(expression, assignments) == zero:
            return

        remaining = tuple(x for x in assignments if parity(x & expression) == 0)
        if any(p and len({(x >> i) & 1 for x in remaining}) < 2
               for i, p in enumerate(present)):
            return
        yield remaining

    found = set()
    for order in itertools.permutations(range(3)):
        for first, second in itertools.combinations(triple, 2):
            third = next(i for i in triple if i not in (first, second))
            frontier = {initial}
            for gate in order:
                next_frontier = set()
                for assignments in frontier:
                    if gate == 0:
                        for middle in branch(assignments, active & (1 << first),
                                             active & (1 << second),
                                             white[first] or white[second]):
                            next_frontier.update(branch(
                                middle, active & ((1 << first) | (1 << second)),
                                active & (1 << third),
                                white[first] or white[second] or white[third]))
                    else:
                        i, j = binary[gate - 1]
                        next_frontier.update(branch(assignments, active & (1 << i),
                                                    active & (1 << j), white[i] or white[j]))
                frontier = next_frontier
            for assignments in frontier:
                colors = []
                for indices in outputs:
                    expression = sum(1 << i for i in indices if present[i])
                    values = evaluate(expression, assignments)
                    colors.append(int(not any(white[i] for i in indices) and any(values)))
                found.add((assignments, tuple(colors)))
    return found


class TestMCTruthAssignmentOracle(unittest.TestCase):
    def test_all_local_states_both_directions(self):
        for direction in ("forward", "backward"):
            table = column_states(direction)
            for cells in itertools.product(range(3), repeat=4):
                present = tuple(int(c == 1) for c in cells)
                white = tuple(int(c == 2) for c in cells)
                active = sum(1 << i for i, p in enumerate(present) if p)
                initial = tuple(x for x in range(16) if not x & ~active)
                actual = set()
                for state in table:
                    if state.present != present or state.white != white:
                        continue
                    survivors = tuple(x for x in initial
                                      if all(parity(x & row) == 0 for row in state.basis))
                    self.assertEqual(len(initial), len(survivors) * 2 ** state.rank)
                    actual.add((survivors, state.output))
                expected = oracle(present, white, direction)
                self.assertEqual(expected, actual, (direction, cells, expected - actual, actual - expected))

    def test_all_five_color_inputs_and_joint_output_costs(self):
        # Cross-check every paired blue/red solution space against independent
        # truth-table enumeration, not just input masks or one witness.
        colors = {'C': (0, 0, 0), 'B': (1, 0, 0), 'R': (0, 0, 1),
                  'G': (1, 0, 1), 'W': (0, 1, 0)}
        reverse = {(0, 0): 'C', (1, 0): 'B', (0, 1): 'R', (1, 1): 'G'}
        for direction in ('forward', 'backward'):
            table = column_states(direction)
            pairs, color_pairs, outcomes = 0, set(), set()
            for coloring in itertools.product(colors, repeat=4):
                triples = tuple(colors[color] for color in coloring)
                white = tuple(bits[1] for bits in triples)
                masks = (tuple(bits[0] for bits in triples),
                         tuple(bits[2] for bits in triples))
                expected = [oracle(mask, white, direction) for mask in masks]
                actual = []
                for mask in masks:
                    active = sum(1 << i for i, p in enumerate(mask) if p)
                    initial = tuple(x for x in range(16) if not x & ~active)
                    states = set()
                    for state in table:
                        if state.white == white and state.present == mask:
                            values = tuple(x for x in initial if all(
                                parity(x & row) == 0 for row in state.basis))
                            states.add((values, state.output))
                    actual.append(states)
                expected_joint = set(itertools.product(*expected))
                actual_joint = set(itertools.product(*actual))
                self.assertEqual(actual_joint, expected_joint, (direction, coloring))
                pairs += len(actual_joint)
                outwhite = tuple(int(any(white[i] for i in row))
                                 for row in OUTPUT_MASKS[direction])
                for (bvalues, boutput), (rvalues, routput) in actual_joint:
                    output = tuple('W' if outwhite[i] else reverse[(boutput[i], routput[i])]
                                   for i in range(4))
                    brank = sum(masks[0]) - (len(bvalues).bit_length() - 1)
                    rrank = sum(masks[1]) - (len(rvalues).bit_length() - 1)
                    color_pairs.add((coloring, output))
                    outcomes.add((coloring, output, brank, rrank))
            self.assertEqual((pairs, len(color_pairs), len(outcomes)),
                             (2692, 1789, 2412), direction)


if __name__ == "__main__":
    unittest.main()
