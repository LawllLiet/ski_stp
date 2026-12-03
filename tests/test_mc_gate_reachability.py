"""核对 MC 方程候选集与实际 XOR 门执行轨迹的列内可达空间。"""
from itertools import product
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mc_subspace_reference import (
    enumerate_constraint_sequences,
    enumerate_mc,
    reduce_vector,
)


class MCGateReachabilityTest(unittest.TestCase):
    def test_candidate_spaces_match_gate_trajectories(self):
        # 三种互斥状态覆盖当前色、白色和既非白色也不含当前色。
        for direction in ("forward", "backward"):
            for cells in product(("color", "white", "other"), repeat=4):
                present = tuple(int(cell == "color") for cell in cells)
                white = tuple(int(cell == "white") for cell in cells)
                with self.subTest(direction=direction, cells=cells):
                    candidates = {
                        result.basis
                        for result in enumerate_constraint_sequences(
                            present, direction, white
                        )
                    }
                    # 允许参考门枚举器走全部路径，再独立过滤最终存在
                    # 单个有色输入被固定的行空间；行空间只增不减。
                    gates = {
                        result.basis
                        for result in enumerate_mc(
                            present, direction, white, forbid_fixed_inputs=False
                        )
                        if all(
                            reduce_vector(1 << i, result.basis)
                            for i, enabled in enumerate(present) if enabled
                        )
                    }
                    self.assertSetEqual(candidates, gates)


if __name__ == "__main__":
    unittest.main()
