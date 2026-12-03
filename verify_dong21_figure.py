#!/usr/bin/env python3
"""Validate a transcription of Dong21 Fig. 8 against production local constraints.

The fixture is intentionally separate from this checker: X/Y/Z are mappings from
round to 16 row-major C/B/R/W/G colors and TK has three lanes of 23 states.
The split is Y1; MC12 is the matching boundary. No STP is needed.
"""
import argparse
from collections import Counter
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

import stp_backend as gp
from CPMITM_LIN import Cell, add_3xor, add_enc_gate, add_mc_backward, add_mc_forward, add_sc
from lin_rules import COLOR_BITS, BITS_COLOR, SHIFT, PT, match_equations, column_indices
from model_stp import _add_sr


def put(cell, color):
    for var, value in zip((cell.b, cell.w, cell.red), COLOR_BITS[color]):
        var.X = value


def bits(model, name, inputs, ds, art):
    b = int(any(COLOR_BITS[x][0] for x in inputs))
    w = int(any(COLOR_BITS[x][1] for x in inputs))
    r = int(any(COLOR_BITS[x][2] for x in inputs))
    values = {'PB': b, 'PW': w, 'PR': r, 'AB_not': 1-w, 'AR_not': 1-w,
              'AB': b*(1-w), 'AR': r*(1-w), 'dEncB': ds[0], 'dEncR': ds[1]}
    if art:
        values.update(dKsaB=ds[2], dKsaR=ds[3])
    for suffix, value in values.items():
        model.vars[name + '_' + suffix].X = value


def valid(model):
    try:
        model.validate()
        return True
    except ValueError:
        return False


@lru_cache(None)
def gate(inputs, output, art=False):
    m = gp.Model('local_gate')
    ins = [Cell(m, 'i'+str(i)) for i in range(len(inputs))]
    out = Cell(m, 'out')
    if art:
        add_3xor(m, *ins, out, 'gate')
    else:
        add_enc_gate(m, ins, out, 'gate')
    for cell, color in zip(ins, inputs): put(cell, color)
    put(out, output)
    outcomes = []
    for ds in product((0, 1), repeat=4 if art else 2):
        bits(m, 'gate', inputs, ds, art)
        if valid(m):
            outcomes.append(tuple(ds) if art else tuple(ds) + (0, 0))
    return tuple(outcomes)


@lru_cache(None)
def sc(src, dst):
    m = gp.Model('local_sc')
    a, b = Cell(m, 'a'), Cell(m, 'b')
    ell = m.addVar(vtype=gp.GRB.BINARY, name='ell')
    add_sc(m, a, b, ell, 'sc')
    put(a, src); put(b, dst)
    ell.X = 0
    m.vars['sc_g'].X = COLOR_BITS[src][0] * COLOR_BITS[src][2]
    return valid(m)


def state(data, name, rnd):
    try: value = data[name][str(rnd)]
    except (KeyError, TypeError) as e: raise ValueError(f'missing {name}[{rnd}]') from e
    if len(value) != 16 or any(x not in COLOR_BITS for x in value):
        raise ValueError(f'invalid {name}[{rnd}]: {value!r}')
    return value


def verify(data):
    errors, entries, ambiguous, mc_rank, duplicates = [], [], [], [], []
    X = [state(data, 'X', r) for r in range(23)]
    Y = [state(data, 'Y', r) for r in range(23)]
    Z = [state(data, 'Z', r) for r in range(23)]
    tk = data['TK']
    if len(tk) != 3 or any(len(lane) != 23 for lane in tk):
        raise ValueError('TK must contain 3 lanes of 23 states')
    for lane in range(3):
        for rnd, color in enumerate(tk[lane]):
            if len(color) != 16 or any(c not in COLOR_BITS for c in color):
                raise ValueError(f'invalid TK[{lane}][{rnd}]')
            if rnd and ''.join(tk[lane][rnd-1][i] for i in PT) != color:
                errors.append(f'TK permutation lane={lane+1} round={rnd}')
    for rnd in range(23):
        # Exercise the actual model builder's SR constraints.
        m = gp.Model('sr'); y = [Cell(m, f'y{i}') for i in range(16)]
        z = [Cell(m, f'z{i}') for i in range(16)]
        _add_sr(m, rnd, y, z)
        for i in range(16): put(y[i], Y[rnd][i]); put(z[i], Z[rnd][i])
        if not valid(m): errors.append(f'SR round={rnd}')
    # Fig. 8 omits the S-box; for C/B/R/W its two sides have the same
    # color under the project's no-LIN SC rule. Check that inferred mapping.
    for rnd in range(23):
        for i, color in enumerate(X[rnd]):
            if not sc(color, color): errors.append(f'SC round={rnd} cell={i}')
    # The paper's X is the ART input (project U); backward ART1 ends at the Y1 split.
    for rnd in range(23):
        forward = 2 <= rnd <= 12
        for i in range(16):
            choices = []
            for u in (X[rnd][i],):
                if i >= 8:
                    if u == Y[rnd][i]: choices.append((u, (0, 0, 0, 0)))
                else:
                    ins = ((u if forward else Y[rnd][i]),) + tuple(tk[l][rnd][i] for l in range(3))
                    out = Y[rnd][i] if forward else u
                    choices += [(u, d) for d in gate(ins, out, True)]
            if not choices:
                errors.append(f'ART round={rnd} cell={i} X={X[rnd][i]} Y={Y[rnd][i]} TK={"".join(tk[l][rnd][i] for l in range(3))}')
            else:
                counts = sorted(set(d for _, d in choices))
                if len(counts) > 1: ambiguous.append(f'ART round={rnd} cell={i}: {counts}')
                entries.append(('ART', rnd, i, counts[0]))
    # Forward MC: 1..11; backward MC: 0,13..21. MC12 is the matching boundary.
    # MC22 output is outside the diagram, so it is not tied to X0.
    for rnd in list(range(1, 12)) + list(range(13, 22)) + [0]:
        fwd = 1 <= rnd <= 11
        m = gp.Model('mc')
        z = [Cell(m, f'z{i}') for i in range(16)]
        x = [Cell(m, f'x{i}') for i in range(16)]
        (add_mc_forward if fwd else add_mc_backward)(m, z, x, 'mc')
        nxt = (rnd + 1) % 23
        for i in range(16): put(z[i], Z[rnd][i]); put(x[i], X[nxt][i])
        all_feasible = True
        for c in range(4):
            selected = {'B': [], 'R': []}
            a,b,cc,d = (Z[rnd][c+4*k] for k in range(4))
            aa,bb,gg,ee = (X[nxt][c+4*k] for k in range(4))
            if fwd:
                checks = [('a',(a,cc,d),aa),('g',(b,cc),gg),('e',(a,cc),ee)]
            else:
                checks = [('b',(bb,gg,ee),b),('c',(bb,ee),cc),('d',(aa,ee),d)]
            for label, ins, out in checks:
                opts = gate(ins, out)
                if not opts:
                    errors.append(f'MC round={rnd} col={c} gate={label} inputs={"".join(ins)} output={out}')
                    all_feasible = False
                    continue
                ds = opts[0]
                if len(opts) > 1: ambiguous.append(f'MC round={rnd} col={c} gate={label}: {opts}')
                bits(m, 'mc_'+label+str(c), ins, ds[:2], False)
                entries.append(('MC', rnd, f'{label}{c}', ds))
                # Input masks are relative to four formal MC input cells. A local
                # rank check cannot establish independence across prior rounds.
                positions = ({'a': (0,2,3), 'g': (1,2), 'e': (0,2)} if fwd else
                             {'b': (1,2,3), 'c': (1,3), 'd': (0,3)})[label]
                for color, delta in (('B', ds[0]), ('R', ds[1])):
                    if delta:
                        mask = sum(1 << k for k, value in zip(positions, ins)
                                   if COLOR_BITS[value][0 if color == 'B' else 2])
                        selected[color].append(mask)
            for color, rows in selected.items():
                if rows:
                    pivots = {}
                    for row in rows:
                        while row:
                            pivot = row.bit_length() - 1
                            if pivot not in pivots:
                                pivots[pivot] = row
                                break
                            row ^= pivots[pivot]
                    mc_rank.append({'round': rnd, 'column': c, 'color': color,
                                    'consumption_count': len(rows), 'local_rank': len(pivots),
                                    'input_masks': [format(v, '04b') for v in rows]})
            # Supply the actual production model's deduplication auxiliaries.
            # Raw gate deltas above are retained to audit the correction.
            first, second, extra = ('a', 'e', d) if fwd else ('b', 'c', gg)
            for color, bit in (('B', 0), ('R', 2)):
                left = int(m.vars[f'mc_{first}{c}_dEnc{color}'].X)
                right = int(m.vars[f'mc_{second}{c}_dEnc{color}'].X)
                both = left * right
                not_extra = 1 - COLOR_BITS[extra][bit]
                duplicate = both * not_extra
                prefix = f'mc_dup{c}_{color}'
                m.vars[prefix + '_both'].X = both
                m.vars[prefix + '_not'].X = not_extra
                m.vars[prefix].X = duplicate
                m.vars[f'mc_{second}{c}_net_dEnc{color}'].X = right - duplicate
                if duplicate:
                    duplicates.append({'round': rnd, 'column': c, 'color': color,
                                       'suppressed_gate': f'{second}{c}'})
        if all_feasible and not valid(m): errors.append(f'MC production wiring/copy round={rnd}')
    totals = Counter()
    for op, rnd, where, ds in entries:
        for label, number in zip(('enc_b','enc_r','ksa_b','ksa_r'), ds):
            totals[label] += number
    net = totals.copy()
    for item in duplicates:
        net['enc_' + item['color'].lower()] -= 1
    return {'errors': errors, 'ambiguous': ambiguous, 'consumption': dict(net),
            'raw_consumption': dict(totals), 'mc_duplicates': duplicates,
            'mc_local_rank': mc_rank,
            'enc_after_mc_local_rank_adjustment': {
                color: totals['enc_'+color.lower()] - sum(
                    v['consumption_count']-v['local_rank'] for v in mc_rank
                    if v['color'] == color) for color in ('B', 'R')},
            'caveat': 'Totals cover literal color-compatible gates only; the four paper-white versus project-green ART cases need a semantic mapping and are not counted. MC rank uses formal input cells and does not establish independence across rounds.',
            'raw_nonzero': [{'operation': op, 'round': r, 'position': i, 'enc_b': d[0],
                         'enc_r': d[1], 'ksa_b': d[2], 'ksa_r': d[3]}
                        for op,r,i,d in entries if any(d)],
            'initial_Y1': dict(Counter(Y[1])),
            'initial_TK1': dict(Counter(''.join(lane[1] for lane in tk))),
            'match_equations': [[list(eq) for eq in match_equations(
                [int(Z[12][i] == 'W') for i in column_indices(c)],
                [int(X[13][i] == 'W') for i in column_indices(c)])] for c in range(4)]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('fixture', nargs='?', default=str(Path(__file__).parent / 'tests/fixtures/dong21_fig8.json')); args = p.parse_args()
    with open(args.fixture, encoding='utf-8') as f: data = json.load(f)
    result = verify(data)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return bool(result['errors'] or result['ambiguous'])

if __name__ == '__main__':
    raise SystemExit(main())
