"""Solver-free MC accounting audit against GF(2) rank for independent inputs.

The test checks the generated model on every five-colour input and every
locally allowed cancellation pattern. It does not prove cross-column, cross-
round or correlated-variable independence, nor output-colour realizability.
"""
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stp_backend as gp
from CPMITM_LIN import Cell, add_mc_forward, add_mc_backward

COLORS = ((0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1), (0, 1, 0))
# rows are input-index masks of the three XOR gates, in return order
ROWS = ((0b1101, 0b0110, 0b0101), (0b1110, 0b1010, 0b1001))


def rank(rows):
    basis = {}
    for row in rows:
        while row:
            bit = row.bit_length() - 1
            if bit in basis:
                row ^= basis[bit]
            else:
                basis[bit] = row
                break
    return len(basis)


def set_cell(cell, color):
    cell.b.X, cell.w.X, cell.red.X = color


def permitted(input_colors, row):
    cells = [input_colors[i] for i in range(4) if row & (1 << i)]
    if any(c[1] for c in cells):
        return ((0,), (0,))
    return tuple((0, 1) if sum(c[part] for c in cells) >= 2 else (0,)
                 for part in (0, 2))


def output_color(input_colors, row, delta):
    cells = [input_colors[i] for i in range(4) if row & (1 << i)]
    if any(c[1] for c in cells):
        return (0, 1, 0)
    return (int(any(c[0] for c in cells)) - delta[0], 0,
            int(any(c[2] for c in cells)) - delta[1])


def complete_helpers(model):
    # _not variables are defined by a linear equation flipped + source = 1.
    negations = {}
    for c in model.constraints:
        if c[0] == '=':
            expr = c[1]
            if expr.constant == -1 and len(expr.terms) == 2:
                for name, coef in expr.terms.items():
                    if name.endswith('_not') and coef == 1:
                        others = [n for n, v in expr.terms.items() if n != name and v == 1]
                        if others:
                            negations[name] = others[0]
    for c in model.constraints:
        if c[0] in ('booland', 'boolor'):
            op, result, args = c
            for arg in args:
                if arg.name in negations:
                    arg.X = 1 - model.vars[negations[arg.name]].X
            result.X = int(all(a.X for a in args) if op == 'booland'
                           else any(a.X for a in args))


class MCRankExhaustive(unittest.TestCase):
    def test_all_masks_and_gate_subsets_have_only_the_claimed_dependency(self):
        for direction, rows in enumerate(ROWS):
            duplicate_pair = (0, 2) if direction == 0 else (0, 1)
            extra = 3 if direction == 0 else 2
            for mask in range(16):
                for selected in product((0, 1), repeat=3):
                    projected = [row & mask for row, take in zip(rows, selected) if take]
                    # Local cancellation requires at least two same-colour inputs.
                    if any(bin(row).count('1') < 2 for row in projected):
                        continue
                    duplicate = (selected[duplicate_pair[0]] and selected[duplicate_pair[1]]
                                 and not (mask & (1 << extra)))
                    self.assertEqual(sum(selected) - duplicate, rank(projected),
                                     (direction, mask, selected, projected))

    def test_actual_constraints_and_rank_for_all_five_colour_inputs(self):
        for direction, rows in enumerate(ROWS):
            model = gp.Model('mc_rank')
            zin = [Cell(model, f'z{i}') for i in range(16)]
            xout = [Cell(model, f'x{i}') for i in range(16)]
            counters = (add_mc_forward if direction == 0 else add_mc_backward)(
                model, zin, xout, 'mc')
            inputs, outputs = (zin, xout) if direction == 0 else (xout, zin)
            input_indices = (0, 4, 8, 12)
            gate_outputs = (0, 8, 12) if direction == 0 else (4, 8, 12)
            copy_in, copy_out = ((0, 4) if direction == 0 else (4, 0))
            extra_index = 3 if direction == 0 else 2
            pair = (0, 2) if direction == 0 else (0, 1)
            second = pair[1]
            for colors in product(COLORS, repeat=4):
                choices = [choices for row in rows for choices in permitted(colors, row)]
                for flat in product(*choices):
                    for var in model.vars.values():
                        var.X = 0
                    for i, col in zip(input_indices, colors):
                        set_cell(inputs[i], col)
                    set_cell(outputs[copy_out], colors[copy_in // 4])
                    selected = [(flat[2*i], flat[2*i+1]) for i in range(3)]
                    for i, (row, index, delta) in enumerate(zip(rows, gate_outputs, selected)):
                        set_cell(outputs[index], output_color(colors, row, delta))
                        for q in range(2):
                            counters.raw_deltas[i][q].X = delta[q]
                    for q, part in enumerate((0, 2)):
                        duplicate = int(selected[pair[0]][q] and selected[pair[1]][q]
                                        and not colors[extra_index][part])
                        counters.corrections[0][q].X = duplicate
                        counters[second][q].X = selected[second][q] - duplicate
                    complete_helpers(model)
                    # A non-white extra input without q makes the two gate
                    # expressions identical in q, so their raw deltas must
                    # agree. Check that the actual model rejects the opposite.
                    synced = all(colors[extra_index][1] or colors[extra_index][part]
                                 or selected[pair[0]][q] == selected[pair[1]][q]
                                 for q, part in enumerate((0, 2)))
                    if not synced:
                        with self.assertRaises(ValueError):
                            model.validate()
                        continue
                    try:
                        model.validate()
                    except ValueError as error:
                        self.fail(f'direction={direction}, colors={colors}, deltas={selected}: {error}')
                    for q, part in enumerate((0, 2)):
                        mask = sum(colors[i][part] << i for i in range(4))
                        projected = [row & mask for row, delta in zip(rows, selected) if delta[q]]
                        self.assertEqual(sum(c[q].X for c in counters), rank(projected),
                                         (direction, colors, selected, q, projected))


if __name__ == '__main__':
    unittest.main()
