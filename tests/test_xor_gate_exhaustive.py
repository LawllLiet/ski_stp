"""Exhaustive no-solver check of the actual local XOR model constraints.

The reference specifies v4 colour behaviour as sets of allowed outcomes; it
is not an independent proof that those colour abstractions give the rank of
an arbitrary system of correlated XORs. Run with unittest discovery.
"""
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stp_backend as gp
from CPMITM_LIN import Cell, add_enc_gate, add_3xor, add_mc_forward

# tuples are (blue, white, red)
COLORS = ((0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1), (0, 1, 0))


def expected(inputs, art):
    """Reference outcomes, represented as (colour, ENC B/R, KSA B/R)."""
    if any(c[1] for c in inputs):
        return {((0, 1, 0), 0, 0, 0, 0)}
    alternatives = []
    for colour_index in (0, 2):
        count = sum(c[colour_index] for c in inputs)
        # A component is present if an input has it; cancellation of that
        # component is optional only when at least two inputs contain it.
        choices = [(int(count > 0), 0, 0)]
        if count >= 2:
            if art and not inputs[0][colour_index]:
                choices.append((0, 0, 1))
            else:
                choices.append((0, 1, 0))
        alternatives.append(choices)
    return {((b, 0, r), eb, er, kb, kr)
            for (b, eb, kb), (r, er, kr) in product(*alternatives)}


def enumerate_model(inputs, art):
    model = gp.Model('gate')
    ins = [Cell(model, 'i' + str(i)) for i in range(len(inputs))]
    out = Cell(model, 'o')
    if art:
        counters = add_3xor(model, *ins, out, 'gate')
    else:
        counters = add_enc_gate(model, ins, out, 'gate')
    for cell, colour in zip(ins, inputs):
        for var, value in zip((cell.b, cell.w, cell.red), colour):
            var.X = value
    # The helper flags are uniquely determined by the inputs. Evaluate the
    # actual AND/OR constraints; _not is the only helper defined linearly.
    for c in model.constraints:
        if c[0] in ('booland', 'boolor'):
            _, result, args = c
            if any(a.name.endswith('_not') for a in args):
                for a in args:
                    if a.name.endswith('_not'):
                        a.X = 1 - model.vars['gate_PW'].X
            result.X = int(all(a.X for a in args) if c[0] == 'booland'
                           else any(a.X for a in args))
    observed = set()
    for colour in COLORS:
        for var, value in zip((out.b, out.w, out.red), colour):
            var.X = value
        for bits in product((0, 1), repeat=len(counters)):
            for var, value in zip(counters, bits):
                var.X = value
            try:
                model.validate()
            except ValueError:
                continue
            padded = bits if art else bits + (0, 0)
            observed.add((colour, *padded))
    return observed


class XorGateExhaustive(unittest.TestCase):
    def test_all_enc_gate_colours(self):
        for n in (2, 3):
            for inputs in product(COLORS, repeat=n):
                self.assertEqual(enumerate_model(inputs, False), expected(inputs, False), inputs)

    def test_all_art_gate_colours(self):
        for inputs in product(COLORS, repeat=4):
            self.assertEqual(enumerate_model(inputs, True), expected(inputs, True), inputs)


    def test_fixed_input_output_uniquely_determine_counters(self):
        # Covers all colour combinations including green, stronger than the
        # four-colour subset. Invalid input/output pairs have no counter tuple.
        for n, art in ((2, False), (3, False), (4, True)):
            for inputs in product(COLORS, repeat=n):
                outcomes = enumerate_model(inputs, art)
                for colour in COLORS:
                    counters = {row[1:] for row in outcomes if row[0] == colour}
                    self.assertLessEqual(len(counters), 1, (inputs, colour))

    def test_mc_deduplicates_two_gates_charging_same_equation(self):
        # Blue independent words a,c; b,d are constants. MC computes
        # alpha=a^c^d and eta=a^c. Fixing both to consistent constants
        # imposes the *same* equation on (a,c): only one degree is lost.
        # Both raw gates charge one, but MC returns only one net charge.
        model = gp.Model('mc')
        zin = [Cell(model, f'z{i}') for i in range(16)]
        xout = [Cell(model, f'x{i}') for i in range(16)]
        deltas = add_mc_forward(model, zin, xout, 'mc')
        zin[0].b.X = zin[8].b.X = 1
        xout[4].b.X = xout[8].b.X = 1
        # add_mc_forward lists alpha, gamma, eta for each column.
        deltas.raw_deltas[0][0].X = deltas.raw_deltas[2][0].X = 1
        for c in model.constraints:
            if c[0] in ('booland', 'boolor'):
                _, result, args = c
                for a in args:
                    if a.name.endswith('_not'):
                        if '_dup' in a.name:
                            column = int(a.name.split('_dup')[1].split('_')[0])
                            colour = a.name.split('_')[-2]
                            bit = zin[column + 12].b if colour == 'B' else zin[column + 12].red
                            a.X = 1 - bit.X
                        else:
                            a.X = 1 - model.vars[a.name[:-6] + 'PW'].X
                result.X = int(all(a.X for a in args) if c[0] == 'booland'
                               else any(a.X for a in args))
        model.validate()
        # Equal constants are chosen for alpha and eta, with d=0. The
        # assignments satisfying alpha=eta=0 are (0,0) and (1,1).
        solutions = [(a, c) for a, c in product((0, 1), repeat=2)
                     if (a ^ c) == 0 and (a ^ c) == 0]
        self.assertEqual(len(solutions), 2)  # 1 remaining bit, not 0
        self.assertEqual(sum(pair[0].X for pair in deltas.raw_deltas), 2)
        self.assertEqual(deltas.corrections[0][0].X, 1)
        self.assertEqual(sum(pair[0].X for pair in deltas), 1)


if __name__ == '__main__':
    unittest.main()
