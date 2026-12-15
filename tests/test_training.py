"""Independent regression and minimization checks for the training experiments."""
import ast
import csv
import json
import tempfile
import unittest
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

from experiments import training
from src.encodings import parameter_encoding
from src.qubo import BinaryPolynomial, QUBO, build_training_qubo

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'tests/reference'
CONFIG = json.loads((ROOT/'config.json').read_text())


def read(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.output = Path(temporary.name)
        cls.results = training.run(CONFIG, cls.output)

    def compare(self, name, fields):
        actual = read(self.output/'csv'/f'{name}.csv')
        expected = read(REFERENCE/f'{name}.csv')
        def normalize(rows):
            return Counter(tuple(row[key] for key in fields) for row in rows)
        self.assertEqual(normalize(actual), normalize(expected), name)

    def test_all_models(self):
        fields = ['design','loss','M','parameter_bits','offset','step','w_exact','b_exact',
                  'direct_risk_exact','qubo_risk_exact','discrepancy_exact']
        self.compare('training_all_models_exact', fields)
        rows = self.results['training_all_models_exact']
        keys = {(r['design'],r['loss'],r['M'],r['w_exact'],r['b_exact']) for r in rows}
        self.assertEqual(len(rows), len(keys))
        self.assertEqual(len(rows), 2944)
        base = [r for r in rows if r['M'] in (None, CONFIG['reference_penalty'])]
        self.assertEqual(len(base), 2560)
        self.assertTrue(all(r['discrepancy_exact']==0 for r in base))

    def test_all_argmins_and_summaries(self):
        self.compare('training_complete_argmin_sets',
                     ['design','loss','M','objective','min_risk_exact','w_exact','b_exact'])
        self.compare('training_objective_verification',
                     ['design','loss','M','models','min_direct_exact','min_qubo_exact',
                      'n_direct_argmin','n_qubo_argmin','same_complete_argmin_set',
                      'maximum_abs_error_exact','discrepant_models'])

    def test_penalty_sensitivity(self):
        name = 'training_penalty_sensitivity'
        self.compare(name, ['loss','M','max_abs_error_exact','min_direct_exact','min_qubo_exact',
                            'signed_min_gap_exact','same_complete_argmin_set','discrepant_models'])
        expected = {(r['loss'],r['M']):r for r in read(REFERENCE/f'{name}.csv')}
        for row in self.results[name]:
            ref = expected[row['loss'],str(row['M'])]
            for field in ('direct_optimal_pairs','qubo_optimal_pairs'):
                pairs = [list(ast.literal_eval(pair)) for pair in ref[field].split(';')]
                self.assertEqual(json.loads(row[field]), pairs)
        rows = self.results[name]
        self.assertEqual(sum(r['max_abs_error_exact']==0 for r in rows), 5)
        self.assertEqual(sum(r['same_complete_argmin_set'] for r in rows), 8)
        self.assertEqual(sum(r['under'] for r in rows), 256)
        self.assertEqual(sum(r['over'] for r in rows), 0)

    def test_common_intervals(self):
        self.compare('training_common_intervals',
                     ['loss','common_interval','min_3bit_exact','min_4bit_exact',
                      'optimal_models_3bit','optimal_models_4bit','delta_4_minus_3_exact'])
        self.compare('training_common_interval_argmin_sets',
                     ['loss','common_interval','parameter_bits','min_risk_exact','w_exact','b_exact'])
        for row in self.results['training_common_intervals']:
            self.assertEqual((row['models_3bit'],row['models_4bit']), (64,225))

    def test_diagnostics(self):
        self.compare('training_predictive_diagnostics',
                     ['design','loss','M','split','w_exact','b_exact','n','mse_exact',
                      'mae_exact','classification_errors'])
        for row in self.results['training_predictive_diagnostics']:
            if row['classification_errors'] is not None:
                self.assertEqual(row['classification_error_rate_exact'], F(row['classification_errors'],row['n']))

    def test_resources_and_exported_coefficients(self):
        name = 'training_resource_profiles'
        self.compare(name, ['design','loss','M','model_parameter_bits','auxiliary_bits','bits',
                            'interactions','min_abs_exact','max_abs_exact','ratio_exact'])
        expected = {(r['design'],r['loss'],r['M']):r for r in read(REFERENCE/f'{name}.csv')}
        for row in self.results[name]:
            ref = expected[row['design'],row['loss'],'' if row['M'] is None else str(row['M'])]
            self.assertLessEqual(abs(row['density']-float(F(ref['density']))), 1e-9)
            self.assertLessEqual(abs(row['log2_ratio']-float(ref['log2_ratio'])), 1e-12)
        name = 'training_qubo_coefficients_exact.json'
        def normalize(path):
            return {(r['design'],r['loss'],str(r['M'] or '')):
                    (r['n_bits'], F(r['constant_rational']),
                     {tuple(t['indices']): F(t['coefficient_exact']) for t in r['terms']})
                    for r in json.loads(path.read_text())}
        self.assertEqual(normalize(self.output/'qubo'/name), normalize(REFERENCE/name))

    def test_reduced_minimization_against_full_local_enumeration(self):
        # A one-observation QUBO permits exhaustive enumeration of every
        # auxiliary bit after fixing the shared parameters, even at p=4.
        # Check both a small and a large penalty for every penalized loss.
        designs = [CONFIG['training']['parameter_encodings'][i]['name'] for i in (0,2)]
        for design in designs:
            enc = parameter_encoding(CONFIG, design)
            for loss in CONFIG['penalized_losses']:
                obs = [(F(1,2),F(-1))] if loss != 'MAE' else [(F(1), F(1,2))]
                for penalty in (1,100):
                    case = {'loss':loss,'design':design,'M':penalty}
                    qubo = build_training_qubo(CONFIG,loss,design,obs,penalty=penalty)
                    rows = list(training.minimized_models(CONFIG,case,qubo,obs))
                    for w,b,_,energy in (rows[0],rows[len(rows)//2],rows[-1]):
                        fixed = dict(enumerate(enc.bits_at(enc.index_of(w))+enc.bits_at(enc.index_of(b))))
                        self.assertEqual(energy,qubo.minimum_rational(fixed))

    def test_sensitivity_and_disjoint_blocks(self):
        design = CONFIG['training']['penalty_sensitivity_encoding']
        case = {'loss':'MAE','design':design,'M':1}
        obs = [(F(1),F(0)),(F(0),F(1))]
        qubo = build_training_qubo(CONFIG,'MAE',design,obs,penalty=1)
        rows = list(training.minimized_models(CONFIG,case,qubo,obs))
        changed = build_training_qubo(CONFIG,'MAE',design,[(F(1),F(1)),obs[1]],penalty=1)
        self.assertNotEqual(rows,list(training.minimized_models(CONFIG,case,changed,[(F(1),F(1)),obs[1]])))
        # A constant shift must affect the actual QUBO risk but not direct risk.
        shifted = QUBO(qubo.polynomial+F(1,7),qubo.n_bits)
        for old,new in zip(rows,training.minimized_models(CONFIG,case,shifted,obs)):
            self.assertEqual(old[:3],new[:3]); self.assertEqual(new[3]-old[3],F(1,7))
        p = 2*parameter_encoding(CONFIG,design).bits
        block = (qubo.n_bits-p)//len(obs)
        invalid = QUBO(qubo.polynomial+BinaryPolynomial({(p,p+block):1}),qubo.n_bits)
        with self.assertRaisesRegex(ValueError,'cross-observation'):
            list(training.minimized_models(CONFIG,case,invalid,obs))


if __name__ == '__main__':
    unittest.main()
