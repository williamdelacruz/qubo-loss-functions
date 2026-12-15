"""Independent checks of generated outputs, using no production or fixture code.

Run after the experiments (or via run_all.py). Scalar enumeration deliberately
retains all local auxiliary pairs, unlike the optimized training procedure.
"""
import csv
import json
import math
import unittest
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path

import mpmath as mp

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / 'results/csv' / name).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def grid(spec, bits=None):
    bits = spec.get('bits', bits)
    if 'interval' in spec:
        low, high = map(F, spec['interval'])
        step = (high-low) / (2**bits-int(spec['upper_included']))
    else:
        low, step = F(spec['offset']), F(spec['step'])
    return tuple(low+i*step for i in range(2**bits))


def exact_least_squares(x, y, degree):
    """Solve the rational normal equations by Gaussian elimination."""
    n = degree+1
    a = [[sum(v**(i+j) for v in x) for j in range(n)] +
         [sum(t*v**i for v,t in zip(x,y))] for i in range(n)]
    for i in range(n):
        pivot = next(j for j in range(i,n) if a[j][i])
        a[i],a[pivot] = a[pivot],a[i]
        scale = a[i][i]
        a[i] = [v/scale for v in a[i]]
        for j in range(n):
            if j != i:
                scale = a[j][i]
                a[j] = [v-scale*w for v,w in zip(a[j],a[i])]
    return tuple(row[-1] for row in a)


def original(loss, x):
    if loss == 'MSE': return x*x
    if loss == 'MAE': return abs(x)
    if loss == 'hinge': return max(F(0),1-x)
    if loss == 'squared-hinge': return max(F(0),1-x)**2
    raise ValueError(loss)


@lru_cache(maxsize=None)
def scalar_minimum(loss, x, m, aux, t_values):
    """Full Cartesian auxiliary enumeration, scaled to exact integers.

    A common denominator for x,u,v makes each energy an integer multiple
    of its inverse square. m is integral in the published experiments.
    """
    d = math.lcm(x.denominator, *(v.denominator for v in aux))
    z = int(x*d)
    values = tuple(int(v*d) for v in aux)
    if loss == 'MAE':
        energy = min((u+v)*d + m*(v-u-z)**2 for u,v in product(values,repeat=2))
    elif loss == 'hinge':
        energy = min(d*(u-(d-z-u+v)*t) + m*(d-z-u+v)**2
                     for u,v,t in product(values,values,t_values))
    elif loss == 'squared-hinge':
        energy = min(xi*xi + m*(z+xi-d-u)**2 for xi,u in product(values,repeat=2))
    else:
        raise ValueError(loss)
    return F(energy,d*d)


class IndependentOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((ROOT/'config.json').read_text())
        cls.coefficients = defaultdict(dict)
        for r in read('polynomial_coefficients.csv'):
            cls.coefficients[int(r['degree'])][int(r['coefficient_index'])] = F(r['coefficient_decimal'])

    def test_rational_calibration(self):
        spec = self.config['polynomial_calibration']
        lo,hi = map(F,spec['margin_interval']); n = spec['number_of_points']
        x = [lo+(hi-lo)*i/(n-1) for i in range(n)]
        y = [F(v<=0) for v in x]
        leading = F(spec['sixth_degree_leading_coefficient'])
        expected = {3:exact_least_squares(x,y,3),
                    6:exact_least_squares(x,[t-leading*v**6 for v,t in zip(x,y)],5)+(leading,)}
        for degree, coefficients in expected.items():
            self.assertEqual(self.coefficients[degree],
                             {i:round(c,spec['coefficient_decimal_places']) for i,c in enumerate(coefficients)})

    def test_individual_scalar_minima(self):
        spec = self.config['individual_losses']; enc = spec['encodings']
        expected = set()
        for loss,k in product(spec['losses'],spec['binary_precisions']):
            penalties = self.config['constraint_penalties'] if loss in self.config['penalized_losses'] else ['']
            labels = spec['BCE_labels'] if loss=='BCE' else ['']
            expected.update((loss,str(k),str(m),str(y),str(i)) for m,y,i in product(penalties,labels,range(2**k)))
        points = read('individual_fidelity.csv')
        self.assertEqual(len(points),len(expected))
        self.assertEqual({tuple(r[f] for f in ('loss','K','M','label','arg_index')) for r in points},expected)
        with mp.workdps(70):
            for r in points:
                loss,k = r['loss'],int(r['K']); x = F(r['arg_value'])
                quantity = 'residual' if loss in ('MSE','MAE') else 'BCE_score' if loss=='BCE' else 'margin'
                self.assertEqual(x,grid(enc[quantity],k)[int(r['arg_index'])])
                if loss in self.config['penalized_losses']:
                    t = tuple(map(int,grid(enc['hinge_t']))) if loss=='hinge' else ()
                    minimum = scalar_minimum(loss,x,int(r['M']),grid(enc['nonnegative_auxiliary'],k),t)
                    ref = orig = original(loss,x)
                elif loss == 'q-loss':
                    q = F(spec['q']); orig = min((1-q)**2,max(F(0),1-x)**2)
                    minimum = ref = min((x-t)**2+(1-q)**2*(t<1) for t in grid(enc['q_t'],k))
                elif loss == 'BCE':
                    y = int(r['label']); z = mp.mpf(x.numerator)/x.denominator
                    minimum = (F(1,2)-y)*x+x*x/8
                    self.assertEqual(F(r['min_qubo_rational']),minimum)
                    self.assertEqual(F(r['abs_fidelity_error']),0)
                    orig = mp.log(1+mp.exp(z))-y*z
                    ref = mp.log(2)+mp.mpf(minimum.numerator)/minimum.denominator
                    self.assertLess(abs(mp.mpf(r['original_loss_value'])-orig),mp.mpf('1e-57'))
                    self.assertLess(abs(mp.mpf(r['abs_approximation_error'])-abs(ref-orig)),mp.mpf('1e-57'))
                    continue
                elif loss in ('cubic','sixth-degree'):
                    c = self.coefficients[3 if loss=='cubic' else 6]
                    minimum = ref = sum(v*x**i for i,v in c.items()); orig = F(x<=0)
                else:
                    minimum = ref = orig = original(loss,x)
                self.assertEqual(F(r['original_loss_value']),orig)
                self.assertEqual(F(r['encoded_reference_value']),ref)
                self.assertEqual(F(r['min_qubo_rational']),minimum)
                self.assertEqual(F(r['abs_fidelity_error']),abs(minimum-ref))
                self.assertEqual(F(r['abs_approximation_error']),abs(ref-orig))

    def test_training_scalar_minima_and_complete_sets(self):
        spec = self.config['training']; by_loss={}
        for task in spec['tasks'].values():
            with (ROOT/task['dataset']).open(newline='',encoding='utf-8') as stream:
                data = [(F(r['x']),F(r['y'])) for r in csv.DictReader(stream) if r['split']=='train']
            by_loss.update({loss:data for loss in task['losses']})
        enc = {e['name']:e for e in spec['parameter_encodings']}
        expected = set()
        for design,e in enc.items():
            for loss in by_loss:
                ms = ([''] if loss not in self.config['penalized_losses'] else
                      self.config['constraint_penalties'] if design==spec['penalty_sensitivity_encoding'] else [self.config['reference_penalty']])
                expected.update((design,loss,str(m),w,b) for m,w,b in product(ms,grid(e),grid(e)))
        points = read('training_all_models_exact.csv'); groups=defaultdict(list)
        self.assertEqual(len(points),len(expected))
        self.assertEqual({(r['design'],r['loss'],r['M'],F(r['w_exact']),F(r['b_exact'])) for r in points},expected)
        for r in points:
            loss = r['loss']; e=enc[r['design']]; w,b=F(r['w_exact']),F(r['b_exact'])
            args = [w*x+b-y if loss in ('MSE','MAE') else y*(w*x+b) for x,y in by_loss[loss]]
            direct = sum(original(loss,x) for x in args)/len(args)
            minimum = direct
            if r['M']:
                aux = grid(spec['nonnegative_auxiliary_encodings'][str(e['bits'])][loss])
                ts = tuple(map(int,grid(self.config['individual_losses']['encodings']['hinge_t']))) if loss=='hinge' else ()
                minimum = sum(scalar_minimum(loss,x,int(r['M']),aux,ts) for x in args)/len(args)
            self.assertEqual(F(r['direct_risk_exact']),direct)
            self.assertEqual(F(r['qubo_risk_exact']),minimum)
            self.assertEqual(F(r['discrepancy_exact']),minimum-direct)
            groups[r['design'],loss,r['M']].append((w,b,direct,minimum))
        actual = read('training_complete_argmin_sets.csv'); expected_optima=set()
        for key,rows in groups.items():
            for index,kind in ((2,'direct'),(3,'qubo')):
                minimum=min(r[index] for r in rows)
                expected_optima.update((*key,kind,minimum,r[0],r[1]) for r in rows if r[index]==minimum)
        self.assertEqual(len(actual),len(expected_optima))
        self.assertEqual({(r['design'],r['loss'],r['M'],r['objective'],F(r['min_risk_exact']),F(r['w_exact']),F(r['b_exact'])) for r in actual},expected_optima)

    def test_resource_metrics_from_serialized_coefficients(self):
        for prefix,fields,filename in [('individual',('loss','K','M','label'),'individual_resources.csv'),('training',('design','loss','M'),'training_resource_profiles.csv')]:
            qubos=json.loads((ROOT/'results/qubo'/f'{prefix}_qubo_coefficients_exact.json').read_text())
            rows=read(filename); lookup={tuple(r[k] for k in fields):r for r in rows}
            self.assertEqual(len(lookup),len(qubos))
            for q in qubos:
                key=tuple('' if q[k] is None else str(q[k]) for k in fields); r=lookup.pop(key)
                n=q['n_bits']; terms={tuple(t['indices']):F(t['coefficient_exact']) for t in q['terms']}
                self.assertEqual(len(terms),len(q['terms']))
                self.assertTrue(all(c and 1<=len(k)<=2 and tuple(sorted(set(k)))==k and 0<=k[0]<=k[-1]<n for k,c in terms.items()))
                edges=sum(len(k)==2 for k in terms); magnitudes=list(map(abs,terms.values()))
                ratio=max(magnitudes)/min(magnitudes)
                self.assertEqual((int(r['bits']),int(r['interactions']),F(r['density_exact'])),(n,edges,F(edges,math.comb(n,2))))
                self.assertEqual((F(r['min_abs_exact']),F(r['max_abs_exact']),F(r['ratio_exact'])),(min(magnitudes),max(magnitudes),ratio))
                self.assertAlmostEqual(float(r['log2_ratio']),math.log2(ratio),places=12)
            self.assertFalse(lookup)


if __name__ == '__main__':
    unittest.main()
