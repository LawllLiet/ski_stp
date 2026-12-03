"""使用独立的逐值穷举核验列内 GF(2) 参考枚举器。"""
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mc_subspace_reference import enumerate_mc, enumerate_constraint_sequences


def surviving_values(mask, rows):
    return [value for value in range(16)
            if not any((value >> i) & 1 for i, enabled in enumerate(mask) if not enabled)
            and all(bin(value & row).count("1") % 2 == 0 for row in rows)]


def output_values(value, direction):
    x0, x1, x2, x3 = ((value >> i) & 1 for i in range(4))
    if direction == "forward":
        return (x0 ^ x2 ^ x3, x0, x1 ^ x2, x0 ^ x2)
    return (x1, x1 ^ x2 ^ x3, x1 ^ x3, x0 ^ x3)


class MCSubspaceReferenceTest(unittest.TestCase):
    def test_all_trajectories_against_value_enumeration(self):
        for direction in ("forward", "backward"):
            for mask in product((0, 1), repeat=4):
                for result in enumerate_mc(mask, direction):
                    values = surviving_values(mask, [step[3] for step in result.steps])
                    self.assertEqual(len(values), 2 ** (sum(mask) - result.cost))
                    # A color is present exactly when this coordinate can vary.
                    outputs = [output_values(value, direction) for value in values]
                    actual = tuple(int(len({output[i] for output in outputs}) > 1)
                                   for i in range(4))
                    self.assertEqual(actual, tuple(bit for _, bit in result.output))

    def test_eta_then_alpha_cannot_fix_lone_d_via_parentheses(self):
        results = list(enumerate_mc((1, 0, 1, 1)))
        eta_first = [r for r in results if r.steps and r.steps[0][0] == "eta"]
        self.assertTrue(eta_first)
        self.assertTrue(all(dict(r.output)["alpha"] == 1 for r in eta_first))

    def test_eta_then_a_xor_d_is_allowed(self):
        results = list(enumerate_mc((1, 0, 1, 1)))
        matching = [r for r in results if len(r.steps) == 2
                    and r.steps[0][:3] == ("eta", "a", "c")
                    and r.steps[1][:3] == ("alpha", "a", "d")]
        self.assertTrue(matching)
        self.assertTrue(all(r.cost == 2 and dict(r.output)["alpha"] == 1
                            and dict(r.output)["eta"] == 0 for r in matching))

    def test_alpha_then_eta_exposes_order_ambiguity(self):
        # 先把 α 固定，再固定 η，每步的操作数都通过当前规则，最终却有 d=0。
        # 不据此判断这条路径是否应被密码分析语义允许。
        results = list(enumerate_mc((1, 0, 1, 1), forbid_fixed_inputs=False))
        matching = [r for r in results if len(r.steps) == 2
                    and [s[0] for s in r.steps] == ["alpha", "eta"]
                    and dict(r.output)["alpha"] == 0 and dict(r.output)["eta"] == 0]
        self.assertTrue(matching)
        self.assertTrue(all(all(not (value & (1 << 3))
                                for value in surviving_values((1, 0, 1, 1), r.basis))
                            for r in matching))

    def test_unrestricted_order_and_white_against_values(self):
        for direction in ("forward", "backward"):
            for inputs in product(("q", "w", "0"), repeat=4):
                mask = tuple(int(cell == "q") for cell in inputs)
                white = tuple(int(cell == "w") for cell in inputs)
                for result in enumerate_constraint_sequences(mask, direction, white):
                    values = surviving_values(mask, [row for _, row in result.steps])
                    self.assertEqual(len(values), 2 ** (sum(mask) - result.cost))
                    outputs = [output_values(value, direction) for value in values]
                    actual = tuple(int(len({output[i] for output in outputs}) > 1)
                                   for i in range(4))
                    self.assertEqual(actual, tuple(bit for _, bit in result.output))

    def test_unrestricted_and_gate_orders_differ(self):
        unrestricted = {r.basis for r in enumerate_constraint_sequences(
            (1, 1, 1, 1), forbid_fixed_inputs=False)}
        gate_order = {r.basis for r in enumerate_mc((1, 1, 1, 1), forbid_fixed_inputs=False)}
        self.assertEqual((len(unrestricted), len(gate_order)), (18, 14))
        self.assertTrue(gate_order <= unrestricted)

    def test_white_third_input_allows_nonwhite_intermediate(self):
        # α = a^c^d：d 白仍能先约束非白的 a^c；不可约束含 d 的式子。
        mask, white = (1, 0, 1, 0), (0, 0, 0, 1)
        results = list(enumerate_constraint_sequences(mask, white_mask=white))
        self.assertTrue(any(r.steps == (("ac", 5),) for r in results))
        self.assertTrue(all(label not in ("ad", "cd", "acd")
                            for r in results for label, _ in r.steps))
        gate_results = list(enumerate_mc(mask, white_mask=white))
        self.assertTrue(any(r.steps and r.steps[0][:3] == ("alpha", "a", "c")
                            for r in gate_results))

    def test_no_original_colored_input_becomes_fixed(self):
        for direction in ("forward", "backward"):
            for inputs in product(("q", "w", "0"), repeat=4):
                mask = tuple(int(cell == "q") for cell in inputs)
                white = tuple(int(cell == "w") for cell in inputs)
                for result in enumerate_constraint_sequences(mask, direction, white):
                    values = surviving_values(mask, result.basis)
                    for i, present in enumerate(mask):
                        if present:
                            self.assertEqual({(value >> i) & 1 for value in values}, {0, 1})
                for result in enumerate_mc(mask, direction, white):
                    values = surviving_values(mask, result.basis)
                    for i, present in enumerate(mask):
                        if present:
                            self.assertEqual({(value >> i) & 1 for value in values}, {0, 1})

    def test_prevents_indirect_fixing_but_preserves_pair_constraints(self):
        mask = (1, 0, 1, 1)
        results = list(enumerate_constraint_sequences(mask))
        sequences = {tuple(label for label, _ in r.steps) for r in results}
        self.assertNotIn(("acd", "ac"), sequences)
        self.assertNotIn(("ac", "acd"), sequences)
        self.assertIn(("ac", "ad"), sequences)
        old_sequences = {tuple(label for label, _ in r.steps)
                         for r in enumerate_constraint_sequences(mask, forbid_fixed_inputs=False)}
        self.assertIn(("acd", "ac"), old_sequences)

    def test_all_scope_allows_additional_xor_but_gate_does_not(self):
        mask = (1, 1, 0, 0)
        gate = list(enumerate_constraint_sequences(mask))
        extended = list(enumerate_constraint_sequences(mask, scope="all"))
        self.assertFalse(any(label == "ab" for r in gate for label, _ in r.steps))
        self.assertTrue(any(r.steps == (("ab", 3),) and r.cost == 1 for r in extended))
        # 带白色的候选依然不能选，扩展范围也不会固定原始有色格。
        for result in enumerate_constraint_sequences((1, 0, 1, 1),
                                                      white_mask=(0, 1, 0, 0), scope="all"):
            self.assertTrue(all("b" not in label for label, _ in result.steps))
            values = surviving_values((1, 0, 1, 1), result.basis)
            self.assertTrue(all({(v >> i) & 1 for v in values} == {0, 1} for i in (0, 2, 3)))

    def test_all_scope_exhaustive_against_values(self):
        for direction in ("forward", "backward"):
            for inputs in product(("q", "w", "0"), repeat=4):
                mask = tuple(int(cell == "q") for cell in inputs)
                white = tuple(int(cell == "w") for cell in inputs)
                all_results = list(enumerate_constraint_sequences(mask, direction, white, scope="all"))
                all_bases = {r.basis for r in all_results}
                gate_bases = {r.basis for r in enumerate_constraint_sequences(mask, direction, white)}
                self.assertTrue(gate_bases <= all_bases)
                for result in all_results:
                    values = surviving_values(mask, [row for _, row in result.steps])
                    self.assertEqual(len(values), 2 ** (sum(mask) - result.cost))
                    for i, present in enumerate(mask):
                        if present:
                            self.assertEqual({(v >> i) & 1 for v in values}, {0, 1})


if __name__ == "__main__":
    unittest.main()
