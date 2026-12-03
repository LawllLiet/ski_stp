"""Check identical MC colour projections using the generated model.

This local consistency condition does not introduce other hidden equations
such as a+d=constant, nor prove independence of inputs across rounds.
"""
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stp_backend as gp
from CPMITM_LIN import Cell, add_mc_backward, add_mc_forward
from test_mc_rank_exhaustive import COLORS, ROWS, complete_helpers, output_color, permitted, set_cell


class MCSynchronization(unittest.TestCase):
    def test_nonwhite_output_colors_against_all_bit_assignments(self):
        # Independently enumerate the q-valued inputs and selected output
        # equations; test closure for all 16 masks, in both MC directions.
        # A colored input is treated as an independent formal bit.
        output_rows = ((0b1101, 0b0001, 0b0110, 0b0101),
                       (0b0010, 0b1110, 0b1010, 0b1001))
        gate_indices = ((0, 2, 3), (1, 2, 3))
        for direction in (0, 1):
            rows = ROWS[direction]
            pair = (0, 2) if direction == 0 else (0, 1)
            extra = 3 if direction == 0 else 2
            for mask in range(16):
                for deltas in product((0, 1), repeat=3):
                    if any(delta and bin(row & mask).count('1') < 2
                           for delta, row in zip(deltas, rows)):
                        continue
                    sync = bool(mask & (1 << extra)) or deltas[pair[0]] == deltas[pair[1]]
                    # Fix each selected output's q component to zero; other
                    # compatible constants have the same dependency rank.
                    solutions = [v for v in range(16) if not v & ~mask
                                 and all(not delta or bin(v & row).count('1') % 2 == 0
                                         for delta, row in zip(deltas, rows))]
                    independent_colors = tuple(
                        int(len({bin(v & row).count('1') % 2 for v in solutions}) > 1)
                        for row in output_rows[direction])
                    local_colors = [int(bool(row & mask)) for row in output_rows[direction]]
                    for gate, out in enumerate(gate_indices[direction]):
                        local_colors[out] -= deltas[gate]
                    self.assertEqual(tuple(local_colors) == independent_colors, sync,
                                     (direction, mask, deltas, local_colors, independent_colors))

    def test_actual_model_all_colours_and_eligible_gate_choices(self):
        # This samples both pure and green participants; every extra colour,
        # direction and tested colour is checked against all eligible choices.
        checked = 0
        for direction, part in product((0, 1), (0, 2)):
            model = gp.Model('mc_sync')
            zin = [Cell(model, f'z{i}') for i in range(16)]
            xout = [Cell(model, f'x{i}') for i in range(16)]
            counters = (add_mc_forward if direction == 0 else add_mc_backward)(
                model, zin, xout, 'mc')
            inputs, outputs = (zin, xout) if direction == 0 else (xout, zin)
            gate_outputs = (0, 8, 12) if direction == 0 else (4, 8, 12)
            copy_in, copy_out = ((0, 4) if direction == 0 else (4, 0))
            pair = (0, 2) if direction == 0 else (0, 1)
            participant_indices = (0, 2) if direction == 0 else (1, 3)
            extra_index = 3 if direction == 0 else 2
            colored = [c for c in COLORS if c[part]]
            for first, second, extra in product(colored, colored, COLORS):
                colors = [COLORS[0]] * 4
                colors[participant_indices[0]] = first
                colors[participant_indices[1]] = second
                colors[extra_index] = extra
                choices = [choice for row in ROWS[direction]
                           for choice in permitted(colors, row)]
                for flat in product(*choices):
                    for var in model.vars.values():
                        var.X = 0
                    for i, color in zip((0, 4, 8, 12), colors):
                        set_cell(inputs[i], color)
                    set_cell(outputs[copy_out], colors[copy_in // 4])
                    selected = [(flat[2*i], flat[2*i+1]) for i in range(3)]
                    for i, (row, out_index, delta) in enumerate(
                            zip(ROWS[direction], gate_outputs, selected)):
                        set_cell(outputs[out_index], output_color(colors, row, delta))
                        for q in range(2):
                            counters.raw_deltas[i][q].X = delta[q]
                    for q, component in enumerate((0, 2)):
                        duplicate = int(selected[pair[0]][q] and selected[pair[1]][q]
                                        and not extra[component])
                        counters.corrections[0][q].X = duplicate
                        counters[pair[1]][q].X = selected[pair[1]][q] - duplicate
                    complete_helpers(model)
                    expected = all(extra[1] or extra[component]
                                   or selected[pair[0]][q] == selected[pair[1]][q]
                                   for q, component in enumerate((0, 2)))
                    try:
                        model.validate()
                        actual = True
                    except ValueError:
                        actual = False
                    self.assertEqual(actual, expected,
                                     (direction, colors, selected, part))
                    checked += 1
        self.assertGreater(checked, 100)


if __name__ == '__main__':
    unittest.main()
