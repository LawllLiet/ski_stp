#!/usr/bin/env python3
"""Audit a model assignment's degree bookkeeping (not a paper-figure replay).

Run with --help for the solver and optional, deliberately weak Dong21 benchmark.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import stp_backend as gp
from model_stp import build_model, enc_accounting, mc_subspace_report
from solve_stp import load_values, run_solver
from lin_rules import ALPHA


def sums(index):
    x = index.X[index.ini_r]
    keys = [cell for lane in index.TK for cell in lane[0]]
    return {
        "initial_enc_b": gp.quicksum(c.b for c in x),
        "initial_enc_r": gp.quicksum(c.red for c in x),
        "initial_ksa_b": gp.quicksum(c.b for c in keys),
        "initial_ksa_r": gp.quicksum(c.red for c in keys),
        "consumed_enc_b": gp.quicksum(index.enc_b),
        "consumed_enc_r": gp.quicksum(index.enc_r),
        "consumed_ksa_b": gp.quicksum(index.ksa_b),
        "consumed_ksa_r": gp.quicksum(index.ksa_r),
    }


def weak_dong_constraints(index, expr):
    # Only the published KSA totals and DoM are constrained. The paper's Y1
    # is not X[ini], and its full state/key diagram is not fixed here.
    return [expr["initial_ksa_b"] == 3, expr["initial_ksa_r"] == 3,
            expr["consumed_ksa_b"] == 2, expr["consumed_ksa_r"] == 2,
            index.GMat == 2, index.nlin == 0]


def value(model, expr):
    return expr.constant + sum(coef * model.vars[name].X
                               for name, coef in expr.terms.items())


def load_sat_output(model, output):
    statuses = re.findall(r'(?m)^\s*(sat|unsat|unknown)\s*$', output)
    if statuses != ['sat'] or '(error' in output or 'unsupported' in output:
        raise ValueError('STP 输出必须包含一次 sat，且不能包含错误；同时必须包含所有变量赋值')
    load_values(model, output)


def audit(model, index, expr):
    totals = {name: value(model, expression) for name, expression in expr.items()}
    totals.update(remaining_enc_b=totals["initial_enc_b"] - totals["consumed_enc_b"],
                  remaining_enc_r=totals["initial_enc_r"] - totals["consumed_enc_r"],
                  remaining_ksa_b=totals["initial_ksa_b"] - totals["consumed_ksa_b"],
                  remaining_ksa_r=totals["initial_ksa_r"] - totals["consumed_ksa_r"],
                  match=sum(int(v.X) for v in index.gammas))
    expected = (index.GDeg1.X, index.GDeg2.X, index.GMat.X)
    actual = (totals["remaining_ksa_b"], totals["remaining_ksa_r"], totals["match"])
    if actual != expected:
        raise ValueError(f"bookkeeping mismatch: computed {actual}, model {expected}")
    guesses = {k: sum(int(v.X) for v in vs) for k, vs in
               (("gb", index.guess_b), ("gr", index.guess_r), ("gbr", index.guess_br))}
    nlin = int(value(model, index.nlin))
    components = {
        "blue": actual[0] - ALPHA * nlin - guesses["gr"] - guesses["gbr"],
        "red": actual[1] - ALPHA * nlin - guesses["gb"] - guesses["gbr"],
        "match": actual[2] - guesses["gb"] - guesses["gr"] - guesses["gbr"],
    }
    return {
        "mc_mode": getattr(index, "mc_mode", "legacy"),
        "totals": totals,
        "enc_accounting": enc_accounting(index),
        "mc_subspace": mc_subspace_report(index),
        "consumption_locations": {
            name: [v.name for v in variables if v.X]
            for name, variables in (("enc_b", index.enc_b), ("enc_r", index.enc_r),
                                    ("ksa_b", index.ksa_b), ("ksa_r", index.ksa_r))
        },
        "consumption_values": {
            name: {v.name: int(v.X) for v in variables if v.X}
            for name, variables in (("enc_b", index.enc_b), ("enc_r", index.enc_r),
                                    ("ksa_b", index.ksa_b), ("ksa_r", index.ksa_r))
        },
        "initial_enc_positions": {
            color: [j for j, c in enumerate(index.X[index.ini_r]) if getattr(c, attr).X]
            for color, attr in (("b", "b"), ("r", "red"))
        },
        "initial_ksa_positions": {
            color: [[lane + 1, j] for lane in range(3)
                    for j, c in enumerate(index.TK[lane][0]) if getattr(c, attr).X]
            for color, attr in (("b", "b"), ("r", "red"))
        },
        "match_by_column": [int(v.X) for v in index.gammas],
        "gnd_counts": guesses,
        "nlin": nlin,
        "objective_components": components,
        "GObj": min(components.values()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tr', required=True, type=int)
    p.add_argument('--ini', required=True, type=int)
    p.add_argument('--mat', required=True, type=int)
    p.add_argument('--stp', default='stp')
    p.add_argument('--time', type=float, default=600, help='秒，0 为无限制')
    p.add_argument('--gnd', action='store_true', help='启用模型的 GnD 抽象')
    p.add_argument('--mc-subspace', action='store_true', help='使用局部方程子空间及秩计算 MC 消耗')
    p.add_argument('--dong21-weak', action='store_true', help='只约束论文 KSA 总数和 DoM；不固定论文特征')
    p.add_argument('--write-only', metavar='FILE', help='只写 SMT-LIB2 查询；不运行求解器')
    p.add_argument('--stp-output', metavar='FILE', help='读取包含全部变量 get-value 的 STP 输出')
    args = p.parse_args()
    if not 2 <= args.tr <= 128 or not 0 <= args.ini < args.tr or not 0 <= args.mat < args.tr or args.ini == args.mat:
        p.error('要求 2 ≤ tr ≤ 128，ini 和 mat 为不同的有效轮号')
    if args.time < 0 or (args.dong21_weak and args.gnd):
        p.error('time 不能为负；dong21-weak 使用无 GnD 基线')
    try:
        model, index = build_model(args.tr, args.ini, args.mat, enable_gnd=args.gnd,
                                   mc_mode='subspace' if args.mc_subspace else 'legacy')
        expr = sums(index)
        extra = weak_dong_constraints(index, expr) if args.dong21_weak else []
        if args.write_only:
            Path(args.write_only).write_text(model.smt(extra), encoding='utf-8')
            print(f'查询已写入 {args.write_only}；此文件仅检查 SAT，不含赋值。')
            return 0
        if args.stp_output:
            output = Path(args.stp_output).read_text(encoding='utf-8')
        else:
            deadline = time.monotonic() + args.time if args.time else None
            status, _ = run_solver(args.stp, model.smt(extra),
                                   max(0.001, deadline - time.monotonic()) if deadline else None)
            if status != 'sat':
                print(json.dumps({'status': status, 'dong21_weak': args.dong21_weak,
                                  'mc_mode': index.mc_mode}, ensure_ascii=False))
                return 0 if status == 'unsat' else 2
            query = model.smt(extra, values=True)
            remaining = deadline - time.monotonic() if deadline else None
            if remaining is not None and remaining <= 0:
                raise RuntimeError('求解已找到 SAT，但提取赋值前达到总时限')
            status, output = run_solver(args.stp, query, remaining)
            if status != 'sat':
                raise RuntimeError(f'提取赋值时状态为 {status}')
        load_sat_output(model, output)
        model.validate(extra)
        result = audit(model, index, expr)
        result.update(status='sat', tr=args.tr, ini=args.ini, mat=args.mat,
                      dong21_weak=args.dong21_weak, gnd_enabled=args.gnd,
                      scope='模型约束和整数记账；未固定或复现论文完整特征')
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f'错误：{exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
