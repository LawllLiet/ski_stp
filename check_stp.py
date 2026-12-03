#!/usr/bin/env python3
"""Check STP parsing and model-value extraction with a tiny SAT query."""
import argparse
import sys

import stp_backend as gp
from solve_stp import load_values, run_solver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stp', default='stp', help='STP 可执行文件路径')
    parser.add_argument('--time', type=float, default=30, help='超时秒数，0 为无限制')
    args = parser.parse_args()
    if args.time < 0:
        parser.error('--time 不能为负')
    model = gp.Model('stp_smoke')
    inputs = [model.addVar(vtype=gp.GRB.BINARY, name=f'x{i}') for i in range(3)]
    for variable, value in zip(inputs, (1, 0, 1)):
        model.addConstr(variable == value)
    outputs = []
    for kind in ('And', 'Or'):
        for count in range(4):
            variable = model.addVar(vtype=gp.GRB.BINARY, name=f'{kind.lower()}{count}')
            getattr(model, 'addGenConstr' + kind)(variable, inputs[:count])
            outputs.append((kind, count, variable))
    try:
        status, output = run_solver(args.stp, model.smt(values=True), args.time or None)
        if status != 'sat':
            raise RuntimeError(f'应得到 sat，实际为 {status}')
        load_values(model, output)
        model.validate()
        for kind, count, variable in outputs:
            values = (1, 0, 1)[:count]
            expected = int(all(values) if kind == 'And' else any(values))
            if variable.X != expected:
                raise RuntimeError(f'{kind}({count}) 的结果错误：{variable.X} != {expected}')
        print('STP 自检通过：SMT-LIB2 解析、0/1/多输入逻辑运算和 get-value 均正常。')
        return 0
    except (RuntimeError, ValueError) as error:
        print(f'STP 自检失败：{error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
