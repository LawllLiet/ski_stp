#!/usr/bin/env python3
"""Inspect the five-color MC subspace table without STP.

Run without --input for counts, or with e.g. --input RCRR for every compatible
blue/red table-state pair. This inspects the abstract column model; it does
not establish concrete cipher or cross-round consistency.
"""
import argparse
from itertools import product
import json

from lin_rules import COLOR_BITS, BITS_COLOR
from mc_subspace_stp import column_states, OUTPUT_MASKS


def cases(direction, coloring):
    """Return all blue/red state pairs matching one four-cell input."""
    if len(coloring) != 4 or any(color not in COLOR_BITS for color in coloring):
        raise ValueError('input must contain exactly four characters from CBRGW')
    triples = [COLOR_BITS[color] for color in coloring]
    white = tuple(bits[1] for bits in triples)
    bmask = tuple(bits[0] for bits in triples)
    rmask = tuple(bits[2] for bits in triples)
    all_states = column_states(direction)
    blue = [(i, state) for i, state in enumerate(all_states)
            if state.white == white and state.present == bmask]
    red = [(i, state) for i, state in enumerate(all_states)
           if state.white == white and state.present == rmask]
    output_white = tuple(int(any(white[i] for i in row))
                         for row in OUTPUT_MASKS[direction])
    result = []
    for (bi, bs), (ri, rs) in product(blue, red):
        out = ''.join(BITS_COLOR[(bs.output[i], output_white[i], rs.output[i])]
                      for i in range(4))
        result.append({
            'output': out,
            'blue': {'table_index': bi, 'rank': bs.rank,
                     'basis': bs.basis, 'witness_steps': bs.steps},
            'red': {'table_index': ri, 'rank': rs.rank,
                    'basis': rs.basis, 'witness_steps': rs.steps},
        })
    return result


def summary(direction):
    input_output, outcomes, pair_count, max_pairs = set(), set(), 0, 0
    for letters in product('CBRGW', repeat=4):
        coloring = ''.join(letters)
        rows = cases(direction, coloring)
        pair_count += len(rows)
        max_pairs = max(max_pairs, len(rows))
        for row in rows:
            input_output.add((coloring, row['output']))
            outcomes.add((coloring, row['output'], row['blue']['rank'], row['red']['rank']))
    return {'direction': direction, 'five_color_inputs': 5 ** 4,
            'input_output_pairs': len(input_output),
            'input_output_and_rank_pairs': len(outcomes),
            'blue_red_table_state_pairs': pair_count,
            'max_table_state_pairs_per_input': max_pairs,
            'scope': 'local gate-derived color model; no cross-round/cross-color proof'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--direction', choices=('forward', 'backward'), default='forward')
    parser.add_argument('--input', help='four colors in MC input order, e.g. RCRR')
    args = parser.parse_args()
    if args.input is None:
        result = summary(args.direction)
    else:
        coloring = args.input.upper()
        try:
            rows = cases(args.direction, coloring)
        except ValueError as error:
            parser.error(str(error))
        result = {'direction': args.direction, 'input': coloring,
                  'count': len(rows), 'cases': rows}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
