"""Regression checks for the literal Fig. 8 comparison (no solver)."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify_dong21_figure import verify


class Dong21FigureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (Path(__file__).parent / 'fixtures/dong21_fig8.json').open() as f:
            cls.figure = json.load(f)
        cls.result = verify(cls.figure)

    def test_exact_compatibility_and_counts(self):
        self.assertEqual(self.result['errors'], [
            'ART round=10 cell=0 X=B Y=W TK=RRR',
            'ART round=12 cell=2 X=B Y=W TK=RRR',
            'ART round=15 cell=0 X=W Y=R TK=BBB',
            'ART round=17 cell=2 X=W Y=R TK=BBB',
        ])
        self.assertEqual(self.result['ambiguous'], [])
        self.assertEqual(self.result['consumption'],
                         dict(enc_b=1, enc_r=8, ksa_b=2, ksa_r=2))
        self.assertEqual(self.result['raw_consumption'],
                         dict(enc_b=1, enc_r=9, ksa_b=2, ksa_r=2))
        self.assertEqual(self.result['mc_duplicates'],
                         [dict(round=1, column=3, color='R', suppressed_gate='e3')])
        self.assertEqual(self.result['enc_after_mc_local_rank_adjustment']['R'], 8)
        self.assertEqual([(x['round'], x['column'], x['consumption_count'], x['local_rank'])
                          for x in self.result['mc_local_rank']], [(1,1,2,2),(1,3,3,2),(2,0,2,2)])
        self.assertEqual(self.result['initial_Y1'], dict(C=7, B=1, R=8))
        self.assertEqual([len(x) for x in self.result['match_equations']], [1,1,0,0])

    def test_shift_rows_change_is_detected(self):
        mutated = dict(self.figure)
        mutated['Z'] = dict(self.figure['Z'])
        z = list(mutated['Z']['1'])
        z[0] = 'B' if z[0] != 'B' else 'R'
        mutated['Z']['1'] = ''.join(z)
        self.assertIn('SR round=1', verify(mutated)['errors'])


if __name__ == '__main__':
    unittest.main()
