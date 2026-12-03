"""列内单色 MC 参考枚举器，不依赖 STP，也不修改生产模型。

输入中存在的颜色分量假设彼此独立，跨列相关性不在模型内。
一个形式向量在约束行空间中为零，当且仅当该表达式固定；右端常数假设
相容，因此只需跟踪齐次部分。执行每个 XOR 时，既可不加约束，也可在
两个操作数当前均非零且不同时，且该运算中原始输入在商空间中按奇偶
抵消后仍至少有两个独立分量，才可令其异或为常量。
三输入门穷举三种括号；各门顺序也穷举。最终重新计算所有输出的颜色。
"""

from dataclasses import dataclass
from itertools import combinations, permutations
import json


def reduce_vector(vector, basis):
    """对行简化基消元，返回商空间中的代表元。"""
    for row in basis:
        vector = min(vector, vector ^ row)
    return vector


def add_row(basis, row):
    """插入独立行并规范化；不改变已建立的行空间。"""
    row = reduce_vector(row, basis)
    if not row:
        return basis
    rows = [min(old, old ^ row) for old in basis] + [row]
    return tuple(sorted(rows, reverse=True))


def independent(left, right, basis):
    l = reduce_vector(left, basis)
    r = reduce_vector(right, basis)
    return bool(l and r and l != r)


def has_two_independent_original_components(vector, basis):
    """避免括号把已相互抵消的原始分量伪装成两个独立操作数。"""
    parity = set()
    for i in range(4):
        if vector & (1 << i):
            reduced = reduce_vector(1 << i, basis)
            if reduced in parity:
                parity.remove(reduced)
            elif reduced:
                parity.add(reduced)
    component_basis = ()
    for item in parity:
        component_basis = add_row(component_basis, item)
    return len(component_basis) >= 2 and bool(reduce_vector(vector, basis))


@dataclass(frozen=True)
class Result:
    order: tuple
    pair: tuple
    # (门, 操作数名称, 操作数名称, 所加入方程的比特向量)
    steps: tuple
    basis: tuple
    output: tuple

    @property
    def cost(self):
        return len(self.basis)


@dataclass(frozen=True)
class SequenceResult:
    steps: tuple  # (方程名, 原始输入比特向量)
    basis: tuple
    output: tuple

    @property
    def cost(self):
        return len(self.basis)


def enumerate_mc(mask, direction="forward", white_mask=(0, 0, 0, 0),
                 forbid_fixed_inputs=True):
    """遍历全部局部执行轨迹。mask 是四输入的 q 色标志，结果是 Result。

    white_mask 标记白色输入，与 mask 不得相交。白色操作数不能受约束，
    三输入门的非白中间运算仍可消耗。输出为 q 分量的形式结果，调用方
    需要自行依白色优先规则遮蔽白色输出。
    默认不允许约束间接固定原始有色输入；False 保留早期宽松口径。
    假设步骤只在原 MC 门的二输入运算上执行；不同门执行先后都保留。
    这是用于评估候选语义的参考，而不是完整的攻击可行性证明。
    """
    if len(mask) != 4 or any(x not in (0, 1, False, True) for x in mask):
        raise ValueError("mask must contain four binary presence values")
    if (len(white_mask) != 4 or any(x not in (0, 1, False, True) for x in white_mask)
            or any(q and w for q, w in zip(mask, white_mask))):
        raise ValueError("white_mask must be binary and disjoint from mask")
    if direction == "forward":
        names = ("a", "b", "c", "d")
        triple, binary = ("a", "c", "d"), {"gamma": ("b", "c"), "eta": ("a", "c")}
        triple_name = "alpha"
        output_names = ("alpha", "beta", "gamma", "eta")
        outputs = (("a", "c", "d"), ("a",), ("b", "c"), ("a", "c"))
    elif direction == "backward":
        names = ("alpha", "beta", "gamma", "eta")
        triple, binary = ("beta", "gamma", "eta"), {"c": ("beta", "eta"), "d": ("alpha", "eta")}
        triple_name = "b"
        output_names = ("a", "b", "c", "d")
        outputs = (("beta",), ("beta", "gamma", "eta"), ("beta", "eta"), ("alpha", "eta"))
    else:
        raise ValueError("direction must be forward or backward")
    vec = {name: (1 << i) if mask[i] else 0 for i, name in enumerate(names)}
    white = dict(zip(names, white_mask))

    def xor(names_):
        value = 0
        for name in names_:
            value ^= vec[name]
        return value

    def choose(basis, steps, gate, left_name, right_name, left, right, white_operand):
        yield basis, steps
        if (not white_operand and independent(left, right, basis)
                and has_two_independent_original_components(left ^ right, basis)):
            row = left ^ right
            next_basis = add_row(basis, row)
            if not forbid_fixed_inputs or not any(
                    mask[i] and not reduce_vector(1 << i, next_basis) for i in range(4)):
                yield next_basis, steps + ((gate, left_name, right_name, row),)

    for order in permutations((triple_name, *binary)):
        for i, j in ((0, 1), (0, 2), (1, 2)):
            p, q = triple[i], triple[j]
            remaining = next(x for x in triple if x not in (p, q))
            states = [((), ())]
            for gate in order:
                new_states = []
                for basis, steps in states:
                    if gate == triple_name:
                        for b1, s1 in choose(basis, steps, gate, p, q, vec[p], vec[q],
                                             white[p] or white[q]):
                            label = f"({p}^{q})"
                            new_states.extend(choose(b1, s1, gate, label, remaining,
                                                     vec[p] ^ vec[q], vec[remaining],
                                                     white[p] or white[q] or white[remaining]))
                    else:
                        left, right = binary[gate]
                        new_states.extend(choose(basis, steps, gate, left, right,
                                                 vec[left], vec[right], white[left] or white[right]))
                states = new_states
            for basis, steps in states:
                output = tuple(int(bool(reduce_vector(xor(parts), basis))) for parts in outputs)
                yield Result(order, (p, q), steps, basis, tuple(zip(output_names, output)))


def enumerate_constraint_sequences(mask, direction="forward", white_mask=(0, 0, 0, 0),
                                   forbid_fixed_inputs=True, scope="gate"):
    """独立候选方程按任意顺序选择；不强制按 XOR 门执行先后。

    正向候选为 ac、ad、cd、acd、bc；逆向为 βη、βγ、γη、βγη、αη。
    每一步把方程原始单元分量化到当前商空间，抵消同向量，并要求剩余
    至少两个独立分量且方程本身非零。含白色输入的方程不可选择。
    默认还要求任意原始有色输入分量始终不被单独固定；可用
    forbid_fixed_inputs=False 查看不限制间接固定原始输入的旧口径。
    scope="gate" 只选 MC 门内部候选；scope="all" 额外允许任意至少
    两个输入的异或作为约束，代表输出阶段额外添加异或，非原 MC 门。
    输出仍为形式 q 分量，调用方负责按白色优先遮蔽。
    """
    if (len(mask) != 4 or len(white_mask) != 4
            or any(x not in (0, 1, False, True) for x in (*mask, *white_mask))
            or any(q and w for q, w in zip(mask, white_mask))):
        raise ValueError("mask and white_mask must be disjoint four-bit masks")
    if direction == "forward":
        names = ("a", "b", "c", "d")
        equations = (("ac", (0, 2)), ("ad", (0, 3)), ("cd", (2, 3)),
                     ("acd", (0, 2, 3)), ("bc", (1, 2)))
        outs = ((0, 2, 3), (0,), (1, 2), (0, 2))
        output_names = ("alpha", "beta", "gamma", "eta")
    elif direction == "backward":
        names = ("alpha", "beta", "gamma", "eta")
        equations = (("beta_eta", (1, 3)), ("beta_gamma", (1, 2)),
                     ("gamma_eta", (2, 3)), ("beta_gamma_eta", (1, 2, 3)),
                     ("alpha_eta", (0, 3)))
        outs = ((1,), (1, 2, 3), (1, 3), (0, 3))
        output_names = ("a", "b", "c", "d")
    else:
        raise ValueError("direction must be forward or backward")
    if scope not in ("gate", "all"):
        raise ValueError("scope must be gate or all")
    if scope == "all":
        existing = {tuple(sorted(indices)) for _, indices in equations}
        extra = []
        for size in range(2, 5):
            for indices in combinations(range(4), size):
                if indices not in existing:
                    label = ("" if direction == "forward" else "_").join(names[i] for i in indices)
                    extra.append((label, indices))
        equations += tuple(extra)

    def vector(indices):
        return sum((1 << i) for i in indices if mask[i])

    def visit(basis, steps, remaining):
        output = tuple((name, int(bool(reduce_vector(vector(indices), basis))))
                       for name, indices in zip(output_names, outs))
        yield SequenceResult(steps, basis, output)
        for label, indices in remaining:
            row = vector(indices)
            if any(white_mask[i] for i in indices):
                continue
            if has_two_independent_original_components(row, basis):
                next_basis = add_row(basis, row)
                if forbid_fixed_inputs and any(mask[i] and not reduce_vector(1 << i, next_basis)
                                               for i in range(4)):
                    continue
                rest = tuple(item for item in remaining if item[0] != label)
                yield from visit(next_basis, steps + ((label, row),), rest)

    yield from visit((), (), equations)


if __name__ == "__main__":
    summary = {}
    for direction in ("forward", "backward"):
        summary[direction] = {}
        for mask in range(16):
            bits = tuple((mask >> i) & 1 for i in range(4))
            outcomes = {(r.output, r.cost) for r in enumerate_mc(bits, direction)}
            summary[direction]["".join(map(str, bits))] = len(outcomes)
    print(json.dumps(summary, indent=2))
