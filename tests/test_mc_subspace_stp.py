"""Solver-free checks of the experimental, table-driven MC constraints."""
from collections import defaultdict
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from CPMITM_LIN import Cell
from mc_subspace_reference import add_row, reduce_vector
from mc_subspace_stp import OUTPUT_MASKS, add_mc_column
from model_stp import build_model, enc_accounting
import stp_backend as gp


class MCSubspaceSTPTest(unittest.TestCase):
    @staticmethod
    def make_column(direction):
        model = gp.Model("mc_column_test")
        inputs = [Cell(model, f"in{i}") for i in range(4)]
        outputs = [Cell(model, f"out{i}") for i in range(4)]
        column = add_mc_column(model, inputs, outputs, direction, "MC")
        return model, inputs, outputs, column

    @staticmethod
    def assign(model, inputs, outputs, column, chosen_blue, chosen_red=None):
        blue_var, blue_state = chosen_blue
        # A no-color red state having the same white input mask is always
        # available.  Both colors must agree on the white input positions.
        red_var, red_state = chosen_red or next(
            (var, state) for var, state in column.selections_r
            if state.white == blue_state.white
            and not any(state.present) and not state.basis
        )
        for var in model.vars.values():
            var.X = 0
        blue_var.X = red_var.X = 1
        column.rank_b.X = blue_state.rank
        column.rank_r.X = red_state.rank
        for i in range(4):
            inputs[i].w.X = blue_state.white[i]
            inputs[i].b.X = blue_state.present[i]
            inputs[i].red.X = red_state.present[i]
            # White OR is a separate model constraint; fill it manually in
            # this solver-free witness rather than pretending to solve it.
            outputs[i].w.X = int(any(blue_state.white[j]
                                      for j in OUTPUT_MASKS[column.direction][i]))
            outputs[i].b.X = blue_state.output[i]
            outputs[i].red.X = red_state.output[i]

    def test_all_blue_states_in_each_direction(self):
        for direction in ("forward", "backward"):
            model, inputs, outputs, column = self.make_column(direction)
            self.assertTrue(column.selections_b)
            for chosen in column.selections_b:
                with self.subTest(direction=direction, state=chosen[1]):
                    self.assign(model, inputs, outputs, column, chosen)
                    model.validate()
                    report = column.audit()
                    self.assertEqual(report["blue"]["rank"], chosen[1].rank)
                    self.assertEqual(report["blue"]["basis"], list(chosen[1].basis))
                    self.assertEqual(report["blue"]["witness_steps"],
                                     [list(step) for step in chosen[1].steps])

    def test_green_inputs_can_select_different_color_subspaces(self):
        for direction in ("forward", "backward"):
            model, inputs, outputs, column = self.make_column(direction)
            blue = next(item for item in column.selections_b
                        if item[1].present == (1, 1, 1, 1)
                        and not any(item[1].white) and item[1].rank == 2)
            red = next(item for item in column.selections_r
                       if item[1].present == (1, 1, 1, 1)
                       and not any(item[1].white) and item[1].rank == 1)
            self.assign(model, inputs, outputs, column, blue, red)
            model.validate()
            audit = column.audit()
            self.assertEqual(audit["blue"]["rank"], 2)
            self.assertEqual(audit["red"]["rank"], 1)
            self.assertNotEqual(audit["blue"]["basis"], audit["red"]["basis"])

    def test_all_five_color_inputs_and_joint_local_states(self):
        # One-color tables have 3^4 inputs; the actual MC has 5^4 input
        # colorings. Check every blue/red table-state pairing compatible with
        # each five-color input, in both directions, against the real model.
        colors = {
            'C': (0, 0, 0), 'B': (1, 0, 0), 'R': (0, 0, 1),
            'G': (1, 0, 1), 'W': (0, 1, 0),
        }
        for direction in ('forward', 'backward'):
            model, inputs, outputs, column = self.make_column(direction)
            blue_groups, red_groups = defaultdict(list), defaultdict(list)
            for var, state in column.selections_b:
                blue_groups[(state.white, state.present)].append((var, state))
            for var, state in column.selections_r:
                red_groups[(state.white, state.present)].append((var, state))
            assignments = 0
            for coloring in product(colors, repeat=4):
                triples = [colors[color] for color in coloring]
                bmask = tuple(bits[0] for bits in triples)
                wmask = tuple(bits[1] for bits in triples)
                rmask = tuple(bits[2] for bits in triples)
                blue = blue_groups[(wmask, bmask)]
                red = red_groups[(wmask, rmask)]
                self.assertTrue(blue and red, (direction, coloring))
                for chosen_blue, chosen_red in product(blue, red):
                    self.assign(model, inputs, outputs, column, chosen_blue, chosen_red)
                    try:
                        model.validate()
                    except ValueError as error:
                        self.fail(f'{direction}, {coloring}: {error}')
                    assignments += 1
            self.assertEqual(assignments, 2692, direction)

    def test_production_wires_gnd_after_cells_and_sums_full_ranks(self):
        for enabled in (False, True):
            model, index = build_model(4, 0, 2, enable_gnd=enabled, mc_mode="subspace")
            self.assertEqual({column.direction for _, _, column in index.mc_subspace},
                             {"forward", "backward"})
            for rnd, col, column in index.mc_subspace:
                for j, cell in enumerate(column.inputs):
                    pos = col + 4 * j
                    if enabled:
                        guessed = next(g for g in index.gnd
                                       if g["round"] == rnd and g["cell"] == pos)
                        self.assertIs(cell, guessed["after"])
                        self.assertEqual(guessed["direction"],
                                         "F" if column.direction == "forward" else "B")
                    else:
                        expected = (index.Z[rnd][pos] if column.direction == "forward"
                                    else index.X[(rnd + 1) % index.tr][pos])
                        self.assertIs(cell, expected)
            # Verify a multibit rank contributes its value, not merely one
            # nonzero location.  This is a bookkeeping test, not a full solve.
            first = index.mc_subspace[0][2]
            first.rank_b.X = 2
            accounting = enc_accounting(index)
            self.assertEqual(accounting["b"]["mc_rank"]["count"], 2)
            self.assertEqual(accounting["b"]["net"]["count"], 2)
            self.assertNotIn("raw", accounting["b"])

    def test_rejects_tampered_output_rank_and_multiple_selectors(self):
        for direction in ("forward", "backward"):
            model, inputs, outputs, column = self.make_column(direction)
            chosen = next(item for item in column.selections_b
                          if not any(item[1].white) and item[1].rank == 0)
            with self.subTest(direction=direction, kind="output"):
                self.assign(model, inputs, outputs, column, chosen)
                outputs[0].b.X ^= 1
                with self.assertRaises(ValueError):
                    model.validate()
            with self.subTest(direction=direction, kind="rank"):
                self.assign(model, inputs, outputs, column, chosen)
                column.rank_b.X = 1
                with self.assertRaises(ValueError):
                    model.validate()
                with self.assertRaises(ValueError):
                    column.audit()
            with self.subTest(direction=direction, kind="two_selectors"):
                self.assign(model, inputs, outputs, column, chosen)
                second = next(var for var, state in column.selections_b
                              if var is not chosen[0] and state.white == chosen[1].white)
                second.X = 1
                with self.assertRaises(ValueError):
                    model.validate()
                with self.assertRaises(ValueError):
                    column.audit()

    def test_no_active_singleton_is_fixed_and_pair_sequence_is_allowed(self):
        for direction in ("forward", "backward"):
            model, inputs, outputs, column = self.make_column(direction)
            for _, state in column.selections_b:
                for i, active in enumerate(state.present):
                    if active:
                        self.assertNotEqual(reduce_vector(1 << i, state.basis), 0,
                                            (direction, state, i))

        model, inputs, outputs, column = self.make_column("forward")
        example = next(item for item in column.selections_b
                       if item[1].present == (1, 0, 1, 1)
                       and not any(item[1].white)
                       and item[1].basis == add_row(add_row((), 0b0101), 0b1001))
        self.assign(model, inputs, outputs, column, example)
        model.validate()
        self.assertEqual(example[1].rank, 2)
        # a=c=d still vary together, so alpha=a^c^d is colored; eta is not.
        self.assertEqual(example[1].output, (1, 1, 1, 0))

        # With a,c,d all present, fixing both alpha and eta would fix d.
        self.assertFalse(any(state.present == (1, 0, 1, 1)
                             and not any(state.white)
                             and state.output[0] == state.output[3] == 0
                             for _, state in column.selections_b))
if __name__ == "__main__":
    unittest.main()
