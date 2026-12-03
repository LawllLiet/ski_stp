"""原 SKINNY MILP 的 STP 后端版本：构造约束并导出着色报告。

运行入口是 solve_stp.py；局部规则采用 GreenCancellation v4。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import stp_backend as gp
from stp_backend import GRB
from mc_subspace_stp import add_mc_column

from CPMITM_LIN import (
    Cell,
    add_3xor,
    add_copy,
    add_gnd,
    add_initial,
    add_match_column,
    add_mc_backward,
    add_mc_forward,
    add_sc,
)
from lin_rules import (
    ALPHA,
    MAX_LIN,
    BITS_COLOR,
    PT,
    SHIFT,
    column_indices,
    format_equation,
    match_equations,
    round_partition,
)


class Index:
    def __init__(self):
        self.tr = 0
        self.ini_r = 0
        self.mat_r = 0
        self.forward = []
        self.backward = []
        self.X = []
        self.U = []
        self.Y = []
        self.Z = []
        self.TK = []
        self.ell = []
        self.gammas = []
        self.enc_b = []
        self.enc_r = []
        self.enc_raw_b = []
        self.enc_raw_r = []
        self.enc_mc_duplicate_b = []
        self.enc_mc_duplicate_r = []
        self.art_enc_b = []
        self.art_enc_r = []
        self.mc_subspace = []
        self.mc_mode = "legacy"
        self.ksa_b = []
        self.ksa_r = []
        self.GObj = None
        self.GDeg1 = None
        self.GDeg2 = None
        self.GMat = None
        self.gnd = []
        self.guess_b = []
        self.guess_r = []
        self.guess_br = []
        self.enable_gnd = True


def _states(model, prefix, rounds):
    return [[Cell(model, f"{prefix}_j{j}_r{r}") for j in range(16)] for r in range(rounds)]


def _record_enc(index, pair, raw_pair=None):
    d_enc_b, d_enc_r = pair
    index.enc_b.append(d_enc_b)
    index.enc_r.append(d_enc_r)
    raw_b, raw_r = raw_pair if raw_pair is not None else pair
    index.enc_raw_b.append(raw_b)
    index.enc_raw_r.append(raw_r)


def _record_mc(index, deltas):
    for pair, raw_pair in zip(deltas, deltas.raw_deltas):
        _record_enc(index, pair, raw_pair)
    for duplicate_b, duplicate_r in deltas.corrections:
        index.enc_mc_duplicate_b.append(duplicate_b)
        index.enc_mc_duplicate_r.append(duplicate_r)


def _record_art(index, deltas):
    d_enc_b, d_enc_r, d_ksa_b, d_ksa_r = deltas
    _record_enc(index, (d_enc_b, d_enc_r))
    index.art_enc_b.append(d_enc_b)
    index.art_enc_r.append(d_enc_r)
    index.ksa_b.append(d_ksa_b)
    index.ksa_r.append(d_ksa_r)


def _add_mc_subspace(model, index, rnd, inputs, outputs, direction):
    for col in range(4):
        cells = column_indices(col)
        column = add_mc_column(model, [inputs[i] for i in cells],
                               [outputs[i] for i in cells], direction,
                               f"MC_r{rnd}_c{col}")
        index.enc_b.append(column.rank_b)
        index.enc_r.append(column.rank_r)
        index.mc_subspace.append((rnd, col, column))


def _add_art(model, index, rnd, pre_art, post_art, forward: bool):
    tk = [index.TK[lane][rnd] for lane in range(3)]
    if forward:
        state_in, state_out = pre_art, post_art
    else:
        state_in, state_out = post_art, pre_art
    for i in range(8):
        _record_art(
            index,
            add_3xor(
                model,
                state_in[i],
                tk[0][i],
                tk[1][i],
                tk[2][i],
                state_out[i],
                f"ART_r{rnd}_j{i}",
            ),
        )
    for i in range(8, 16):
        add_copy(model, state_in[i], state_out[i], f"ARTcopy_r{rnd}_j{i}")


def _add_sr(model, rnd, after_art, after_sr):
    for i in range(16):
        add_copy(model, after_art[SHIFT[i]], after_sr[i], f"SR_r{rnd}_j{i}")


def _gnd_input(model, index, rnd, direction, state_name, cells):
    if not index.enable_gnd:
        return cells
    result = []
    for j, before in enumerate(cells):
        after, (gb, gr, gbr) = add_gnd(model, before, f"GND_{direction}_r{rnd}_j{j}")
        index.guess_b.append(gb)
        index.guess_r.append(gr)
        index.guess_br.append(gbr)
        index.gnd.append(dict(round=rnd, cell=j, direction=direction, state=state_name,
                              before=before, after=after, gb=gb, gr=gr, gbr=gbr))
        result.append(after)
    return result


def _add_round(model, index, rnd, kind):
    x_state = index.X[rnd]
    u_state = index.U[rnd]
    y_state = index.Y[rnd]
    z_state = index.Z[rnd]
    nxt = (rnd + 1) % index.tr
    if kind in ("F", "M"):
        for i in range(16):
            add_sc(model, x_state[i], u_state[i], index.ell[rnd][i], f"SC_r{rnd}_j{i}")
        _add_art(model, index, rnd, u_state, y_state, forward=True)
    else:
        for i in range(16):
            add_sc(model, u_state[i], x_state[i], index.ell[rnd][i], f"SC_r{rnd}_j{i}")
        _add_art(model, index, rnd, u_state, y_state, forward=False)
    _add_sr(model, rnd, y_state, z_state)
    if kind == "F":
        mc_input = _gnd_input(model, index, rnd, "F", "Z", z_state)
        if index.mc_mode == "subspace":
            _add_mc_subspace(model, index, rnd, mc_input, index.X[nxt], "forward")
        else:
            _record_mc(index, add_mc_forward(model, mc_input, index.X[nxt], f"MC_r{rnd}"))
    elif kind == "B":
        mc_input = _gnd_input(model, index, rnd, "B", "X", index.X[nxt])
        if index.mc_mode == "subspace":
            _add_mc_subspace(model, index, rnd, mc_input, z_state, "backward")
        else:
            _record_mc(index, add_mc_backward(model, z_state, mc_input, f"MC_r{rnd}"))
    else:
        for col in range(4):
            x_cells = [z_state[cell] for cell in column_indices(col)]
            y_cells = [index.X[nxt][cell] for cell in column_indices(col)]
            index.gammas.append(add_match_column(model, x_cells, y_cells, f"MAT_c{col}"))


def build_model(total_round, ini_r, mat_r, enable_gnd=True, mc_mode="legacy"):
    """建好模型并设好目标，不求解。"""
    if mc_mode not in ("legacy", "subspace"):
        raise ValueError("mc_mode must be legacy or subspace")
    forward, mat, backward = round_partition(total_round, ini_r, mat_r)
    model = gp.Model(f"skinny_lin_TR{total_round}_ini{ini_r}_mat{mat}")
    model.ModelSense = GRB.MAXIMIZE
    index = Index()
    index.mc_mode = mc_mode
    index.tr = total_round
    index.ini_r = ini_r
    index.mat_r = mat
    index.forward = forward
    index.backward = backward
    index.enable_gnd = enable_gnd
    index.X = _states(model, "X", total_round)
    index.U = _states(model, "U", total_round)
    index.Y = _states(model, "Y", total_round)
    index.Z = _states(model, "Z", total_round)
    index.TK = [_states(model, f"TK{lane+1}", total_round + 1) for lane in range(3)]
    index.ell = [
        [model.addVar(vtype=GRB.BINARY, name=f"ell_j{j}_r{r}") for j in range(16)]
        for r in range(total_round)
    ]

    for rnd in forward:
        _add_round(model, index, rnd, "F")
    _add_round(model, index, mat, "M")
    for rnd in backward:
        _add_round(model, index, rnd, "B")

    for rnd in range(total_round):
        for lane in range(3):
            for i in range(16):
                add_copy(
                    model,
                    index.TK[lane][rnd][PT[i]],
                    index.TK[lane][rnd + 1][i],
                    f"PT_t{lane+1}_r{rnd}_j{i}",
                )

    for cell_i, cell in enumerate(index.X[ini_r]):
        add_initial(model, cell, f"S0_X_j{cell_i}")
    for lane in range(3):
        for cell_i, cell in enumerate(index.TK[lane][0]):
            add_initial(model, cell, f"S0_TK{lane+1}_j{cell_i}")

    ell_vars = [index.ell[r][j] for r in range(total_round) for j in range(16)]
    model.addConstr(gp.quicksum(ell_vars) <= MAX_LIN, name="lin_at_most_two")

    lam_enc_b = gp.quicksum(cell.b for cell in index.X[ini_r])
    lam_enc_r = gp.quicksum(cell.red for cell in index.X[ini_r])
    key_cells = [cell for lane in index.TK for cell in lane[0]]
    lam_ksa_b = gp.quicksum(cell.b for cell in key_cells)
    lam_ksa_r = gp.quicksum(cell.red for cell in key_cells)
    model.addConstr(lam_enc_b == gp.quicksum(index.enc_b), name="bal_enc_b")
    model.addConstr(lam_enc_r == gp.quicksum(index.enc_r), name="bal_enc_r")

    index.GDeg1 = model.addVar(lb=1, ub=48, vtype=GRB.INTEGER, name="GDeg1")
    index.GDeg2 = model.addVar(lb=1, ub=48, vtype=GRB.INTEGER, name="GDeg2")
    index.GMat = model.addVar(lb=1, ub=16, vtype=GRB.CONTINUOUS, name="GMat")
    model.addConstr(index.GDeg1 == lam_ksa_b - gp.quicksum(index.ksa_b), name="dB")
    model.addConstr(index.GDeg2 == lam_ksa_r - gp.quicksum(index.ksa_r), name="dR")
    model.addConstr(index.GMat == gp.quicksum(index.gammas), name="dM")
    index.nlin = gp.quicksum(ell_vars)
    index.n_gb = gp.quicksum(index.guess_b)
    index.n_gr = gp.quicksum(index.guess_r)
    index.n_gbr = gp.quicksum(index.guess_br)
    # 由于 0 <= nLIN <= 2 且 2*ALPHA < 1，以下整数约束等价于
    # 三个扣除 LIN 与 GnD 代价的目标分量均严格大于 0。
    model.addConstr(index.GDeg1 - index.n_gr - index.n_gbr >= 1, name="positive_blue")
    model.addConstr(index.GDeg2 - index.n_gb - index.n_gbr >= 1, name="positive_red")
    model.addConstr(index.GMat - index.n_gb - index.n_gr - index.n_gbr >= 1,
                    name="positive_match")
    return model, index


def _bit(value) -> int:
    rounded = int(round(value))
    if abs(value - rounded) > 1e-5:
        raise ValueError(f"二元变量不是 0/1：{value}")
    return rounded


def _color_of(cell) -> str:
    bits = (_bit(cell.b.X), _bit(cell.w.X), _bit(cell.red.X))
    try:
        return BITS_COLOR[bits]
    except KeyError as exc:
        raise ValueError(f"非法颜色 {bits}") from exc


def _state_colors(cells):
    return [_color_of(cell) for cell in cells]


def enc_accounting(index):
    """展示原始门消耗、MC 列内重复和纳入平衡式的净消耗。"""
    report = {}
    if getattr(index, "mc_mode", "legacy") == "subspace":
        for color in ("b", "r"):
            art = getattr(index, "art_enc_" + color)
            ranks = [getattr(column, "rank_" + color)
                     for _, _, column in index.mc_subspace]

            def summary(variables):
                values = {}
                for var in variables:
                    value = int(round(var.X))
                    if abs(var.X - value) > 1e-5 or value < 0:
                        raise ValueError(f"invalid ENC count for {var.name}: {var.X}")
                    if value:
                        values[var.name] = value
                return {"count": sum(values.values()), "locations": list(values),
                        "values": values}

            report[color] = {"art": summary(art), "mc_rank": summary(ranks),
                             "net": summary(getattr(index, "enc_" + color))}
            if (report[color]["art"]["count"] + report[color]["mc_rank"]["count"]
                    != report[color]["net"]["count"]):
                raise ValueError(f"ENC {color} 的 ART、MC 和总消耗不一致")
        return report
    for color in ("b", "r"):
        net = getattr(index, "enc_" + color)
        raw = getattr(index, "enc_raw_" + color, net)
        duplicate = getattr(index, "enc_mc_duplicate_" + color, [])
        entry = {}
        for label, variables in (("raw", raw), ("mc_duplicate", duplicate), ("net", net)):
            locations = [v.name for v in variables if _bit(v.X)]
            entry[label] = {"count": len(locations), "locations": locations}
        if entry["raw"]["count"] - entry["mc_duplicate"]["count"] != entry["net"]["count"]:
            raise ValueError(f"ENC {color} 的原始、重复和净消耗不一致")
        report[color] = entry
    return report


def mc_subspace_report(index):
    return [{"round": rnd, "column": col, "direction": column.direction,
             "input_state": "Z" if column.direction == "forward" else "X",
             "input_state_round": rnd if column.direction == "forward" else (rnd + 1) % index.tr,
             "input_after_gnd": index.enable_gnd,
             "output_state": "X" if column.direction == "forward" else "Z",
             "output_state_round": (rnd + 1) % index.tr if column.direction == "forward" else rnd,
             "colors": column.audit()}
            for rnd, col, column in getattr(index, "mc_subspace", [])]


def extract_solution(index: Index):
    """读当前解。γ 必须落在整数上，否则凸包没有把掩码夹紧。"""
    gammas = []
    equations = []
    z_colors = _state_colors(index.Z[index.mat_r])
    nxt = (index.mat_r + 1) % index.tr
    x_colors = _state_colors(index.X[nxt])
    for col, gamma_var in enumerate(index.gammas):
        gamma = gamma_var.X
        nearest = int(round(gamma))
        if abs(gamma - nearest) > 1e-5:
            raise ValueError(f"第 {col} 列 γ = {gamma}，不是整数")
        gammas.append(nearest)
        x_white = [1 if z_colors[cell] == "W" else 0 for cell in column_indices(col)]
        y_white = [1 if x_colors[cell] == "W" else 0 for cell in column_indices(col)]
        equations.append(
            [format_equation(terms, col) for terms in match_equations(x_white, y_white)]
        )
    lin_at = [
        [r, j]
        for r in range(index.tr)
        for j in range(16)
        if _bit(index.ell[r][j].X) == 1
    ]
    kind = {}
    for rnd in index.forward:
        kind[rnd] = "forward"
    kind[index.mat_r] = "match"
    for rnd in index.backward:
        kind[rnd] = "backward"
    gnd_at = []
    for entry in index.gnd:
        for key, label in (("gb", "B"), ("gr", "R"), ("gbr", "BR")):
            if _bit(entry[key].X):
                gnd_at.append({"round": entry["round"], "cell": entry["cell"],
                               "direction": entry["direction"], "state": entry["state"],
                               "state_round": (entry["round"] if entry["direction"] == "F"
                                               else (entry["round"] + 1) % index.tr),
                               "before": _color_of(entry["before"]),
                               "after": _color_of(entry["after"]), "type": label})
    return {
        "TR": index.tr,
        "mc_mode": index.mc_mode,
        "ini_r": index.ini_r,
        "mat_r": index.mat_r,
        "GObj": index.GObj.X,
        "GDeg1": int(round(index.GDeg1.X)),
        "GDeg2": int(round(index.GDeg2.X)),
        "GMat": sum(gammas),
        "alpha": ALPHA,
        "nLIN": len(lin_at),
        "lin_at": lin_at,
        "gnd_enabled": index.enable_gnd,
        "gnd_counts": {"gb": sum(_bit(v.X) for v in index.guess_b),
                       "gr": sum(_bit(v.X) for v in index.guess_r),
                       "gbr": sum(_bit(v.X) for v in index.guess_br)},
        "gnd_at": gnd_at,
        "kind": {str(r): kind[r] for r in range(index.tr)},
        "X": [_state_colors(index.X[r]) for r in range(index.tr)],
        "U": [_state_colors(index.U[r]) for r in range(index.tr)],
        "Y": [_state_colors(index.Y[r]) for r in range(index.tr)],
        "Z": [_state_colors(index.Z[r]) for r in range(index.tr)],
        "TK": [
            [_state_colors(index.TK[lane][r]) for r in range(index.tr + 1)]
            for lane in range(3)
        ],
        "match_gamma": gammas,
        "match_equations": equations,
        "enc_accounting": enc_accounting(index),
        "mc_subspace": mc_subspace_report(index),
        "note": (
            "GDeg1 是剩余蓝密钥单元 dB，GDeg2 是剩余红密钥单元 dR，"
            "GMat 是四列 γ 之和，并且至少为 1。绿色按非白参加匹配。"
            "GnD 的 W→G 是双向猜测的着色抽象，不保证与论文完整虚拟状态模型等价；"
            "须独立验证具体猜测的相容性、匹配方程和约束独立性。"
        ),
    }


def format_report(sol) -> str:
    from lin_rules import color_grid

    lines = [
        f"TR={sol['TR']}  ini_r={sol['ini_r']}  mat_r={sol['mat_r']}",
        f"MC mode={sol.get('mc_mode', 'legacy')}",
        f"GObj={sol['GObj']:.6f}",
        f"dB=GDeg1={sol['GDeg1']}  dR=GDeg2={sol['GDeg2']}  dM=GMat={sol['GMat']}",
        f"nLIN={sol['nLIN']}  alpha={sol['alpha']:.6f}  lin_at={sol['lin_at']}",
        f"GnD enabled={sol['gnd_enabled']}  counts={sol['gnd_counts']}",
        f"GnD locations={sol['gnd_at']}",
    ]
    for color, accounting in sol["enc_accounting"].items():
        if sol.get("mc_mode", "legacy") == "subspace":
            lines.append(f"ENC {color}: ART={accounting['art']['count']}  "
                         f"MC rank={accounting['mc_rank']['count']}  "
                         f"net={accounting['net']['count']}")
            for label in ("art", "mc_rank", "net"):
                lines.append(f"  {label} values={accounting[label]['values']}")
        else:
            lines.append(f"ENC {color}: raw={accounting['raw']['count']}  "
                         f"MC duplicates={accounting['mc_duplicate']['count']}  "
                         f"net={accounting['net']['count']}")
            for label in ("raw", "mc_duplicate", "net"):
                lines.append(f"  {label} locations={accounting[label]['locations']}")
    for entry in sol.get("mc_subspace", []):
        lines.append(f"MC round={entry['round']} column={entry['column']} "
                     f"direction={entry['direction']}")
        for color, info in entry["colors"].items():
            lines.append(f"  {color}: rank={info['rank']} basis={info['basis']} "
                         f"gate_order={info['gate_order']} pair={info['triple_pair']} "
                         f"steps={info['witness_steps']}")
    lines.append("")
    for rnd in range(sol["TR"]):
        lines.append(f"round {rnd}  {sol['kind'][str(rnd)]}")
        lines.append("X")
        lines.append(color_grid(sol["X"][rnd]))
        lines.append("Y")
        lines.append(color_grid(sol["Y"][rnd]))
        lines.append("Z")
        lines.append(color_grid(sol["Z"][rnd]))
        lines.append("")
    lines.append("TK1 at round 0")
    lines.append(color_grid(sol["TK"][0][0]))
    lines.append("TK2 at round 0")
    lines.append(color_grid(sol["TK"][1][0]))
    lines.append("TK3 at round 0")
    lines.append(color_grid(sol["TK"][2][0]))
    lines.append("")
    lines.append("match equations")
    for col, (gamma, eqs) in enumerate(zip(sol["match_gamma"], sol["match_equations"])):
        lines.append(f"column {col}  gamma={gamma}")
        if eqs:
            lines.extend(eqs)
        else:
            lines.append("(no equation)")
    lines.append("")
    lines.append(sol["note"])
    return "\n".join(lines) + "\n"

