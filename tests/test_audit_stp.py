"""Small independent arithmetic check for the audit output; no solver needed."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stp_backend as gp
from audit_stp import audit, sums, load_sat_output
from lin_rules import ALPHA


class AuditArithmeticTest(unittest.TestCase):
    def test_totals_locations_and_objective(self):
        model = gp.Model('audit_fixture')

        def bit(name, number):
            var = model.addVar(vtype=gp.GRB.BINARY, name=name)
            var.X = number
            return var

        def cell(name, b, r):
            return SimpleNamespace(b=bit(name + '_b', b), red=bit(name + '_r', r))

        x = [cell('xb', 1, 0), cell('xr', 0, 1)]
        tk = [[[cell(f't{k}b', 1, 0), cell(f't{k}r', 0, 1)]] for k in range(3)]
        enc_b = [bit('encb', 1)]
        enc_r = [bit('encr', 1)]
        ksa_b = [bit('ksab0', 1), bit('ksab1', 1)]
        ksa_r = [bit('ksar0', 1), bit('ksar1', 1)]
        gamma = model.addVar(lb=0, ub=4, vtype=gp.GRB.INTEGER, name='gamma')
        gamma.X = 2
        deg1 = bit('deg1', 1)
        deg2 = bit('deg2', 1)
        gb = bit('gb', 1)
        nlin = bit('nlin', 1)
        index = SimpleNamespace(ini_r=0, X=[x], TK=tk, enc_b=enc_b, enc_r=enc_r,
                                ksa_b=ksa_b, ksa_r=ksa_r, gammas=[gamma],
                                GDeg1=deg1, GDeg2=deg2, GMat=gamma,
                                guess_b=[gb], guess_r=[], guess_br=[], nlin=nlin.expr())
        got = audit(model, index, sums(index))
        for color in ('b', 'r'):
            self.assertEqual(got['totals'][f'initial_ksa_{color}'], 3)
            self.assertEqual(got['totals'][f'consumed_ksa_{color}'], 2)
            self.assertEqual(got['totals'][f'remaining_ksa_{color}'], 1)
            self.assertEqual(got['totals'][f'initial_enc_{color}'], 1)
            self.assertEqual(got['totals'][f'consumed_enc_{color}'], 1)
            self.assertEqual(got['totals'][f'remaining_enc_{color}'], 0)
        self.assertEqual(got['consumption_locations']['ksa_r'], ['ksar0', 'ksar1'])
        self.assertEqual(got['match_by_column'], [2])
        self.assertAlmostEqual(got['objective_components']['blue'], 1 - ALPHA)
        self.assertAlmostEqual(got['objective_components']['red'], -ALPHA)
        self.assertEqual(got['objective_components']['match'], 1)
        self.assertAlmostEqual(got['GObj'], -ALPHA)
        deg1.X = 0
        with self.assertRaisesRegex(ValueError, 'bookkeeping mismatch'):
            audit(model, index, sums(index))

    def test_output_status_and_full_assignment_required(self):
        model = gp.Model('status')
        var = model.addVar(vtype=gp.GRB.BINARY, name='a')
        load_sat_output(model, 'sat\n((a #b1))\n')
        self.assertEqual(var.X, 1)
        for raw in ('unsat\n', 'unknown\n', 'sat\n(error "oops")\n', 'sat\n'):
            with self.assertRaises((ValueError, RuntimeError)):
                load_sat_output(model, raw)

    def test_write_only_constructs_query_without_solver(self):
        script = Path(__file__).resolve().parents[1] / 'audit_stp.py'
        with tempfile.TemporaryDirectory() as directory:
            query = Path(directory) / 'query.smt2'
            subprocess.run([sys.executable, str(script), '--tr', '2', '--ini', '0',
                            '--mat', '1', '--dong21-weak', '--write-only', str(query)],
                           check=True, capture_output=True, text=True)
            contents = query.read_text(encoding='utf-8')
            self.assertIn('(check-sat)', contents)
            self.assertIn('GDeg1', contents)


if __name__ == '__main__':
    unittest.main()
