"""Regression tests for STP's requirement of at least two AND/OR operands."""
from itertools import product
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stp_backend as gp
from model_stp import build_model


def boolean_arities(smt):
    """Walk S-expressions, counting immediate operands of AND and OR."""
    stack = []
    result = []
    for token in re.findall(r'\(|\)|[^\s()]+', smt):
        if token == '(':
            stack.append([None, 0])
        elif token == ')':
            op, count = stack.pop()
            if op in ('and', 'or'):
                result.append((op, count))
            if stack:
                stack[-1][1] += 1
        elif stack:
            if stack[-1][0] is None:
                stack[-1][0] = token
            else:
                stack[-1][1] += 1
    if stack:
        raise ValueError('unbalanced S-expression')
    return result


class STPBooleanEmissionTest(unittest.TestCase):
    def test_zero_one_and_multiple_operands(self):
        for op in ('and', 'or'):
            for count in range(4):
                with self.subTest(op=op, count=count):
                    model = gp.Model('boolean')
                    result = model.addVar(vtype=gp.GRB.BINARY, name='result')
                    args = [model.addVar(vtype=gp.GRB.BINARY, name=f'x{i}')
                            for i in range(count)]
                    getattr(model, 'addGenConstr' + op.title())(result, args)
                    actual = model.assertion(model.constraints[-1])
                    predicates = [f'(= x{i} #b1)' for i in range(count)]
                    expected = ('true' if op == 'and' else 'false') if not count else (
                        predicates[0] if count == 1 else
                        f'({op} ' + ' '.join(predicates) + ')')
                    self.assertEqual(actual, f'(assert (= (= result #b1) {expected}))')
                    self.assertTrue(all(n >= 2 for _, n in boolean_arities(actual)))
                    for values in product((0, 1), repeat=count):
                        for var, value in zip(args, values):
                            var.X = value
                        result.X = int(all(values) if op == 'and' else any(values))
                        model.validate()
                        result.X ^= 1
                        with self.assertRaises(ValueError):
                            model.validate()

    def test_subspace_model_emits_only_valid_boolean_arities(self):
        # Include both directions, where the copied output yields a unary OR.
        model, _ = build_model(4, 0, 2, mc_mode='subspace')
        arities = boolean_arities(model.smt())
        self.assertTrue(arities)
        self.assertTrue(all(count >= 2 for _, count in arities))


if __name__ == '__main__':
    unittest.main()
