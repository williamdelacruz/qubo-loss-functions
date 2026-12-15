"""Presentation regression checks; fixtures are never read by generators."""
import csv
import json
from pathlib import Path
import re
import shutil
import tempfile
import unittest
from unittest.mock import patch

from figures import figure_03, figure_07
from figures.plot_style import plt, rows
from tables.generate_tables import run, ROOT


def normalized_body(text):
    # Ignore whitespace, inline math delimiters and equivalent shorthand fractions.
    text = re.sub(r'\\(t?frac)(\d)(\d)', r'\\\1{\2}{\3}', text)
    return re.sub(r'\s+', '', text.replace('$', ''))


class PresentationTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT/'config.json').read_text())

    def test_all_table_bodies_match_reference(self):
        expected = json.loads((ROOT/'tests/reference/expected_table_bodies.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(ROOT/'data', root/'data')
            shutil.copytree(ROOT/'results/csv', root/'results/csv')
            for path in run(self.config, root):
                text = path.read_text().split(r'\midrule',1)[1].split(r'\bottomrule',1)[0]
                self.assertEqual(normalized_body(text), normalized_body(expected[path.stem]), path.name)

    def test_table_cells_respond_to_generated_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            shutil.copytree(ROOT/'data',root/'data')
            shutil.copytree(ROOT/'results/csv',root/'results/csv')
            p=root/'results/csv/individual_penalty_fidelity.csv'
            with p.open(newline='') as stream:
                data=list(csv.DictReader(stream))
            target=next(r for r in data if (r['loss'],r['K'],r['M'])==('MAE','6','10'))
            target['max_abs_error_exact']='7/16'; target['max_abs_error']='0.4375'
            with p.open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
            run(self.config,root)
            self.assertIn(' & 6 & 0.25 & 0.4375 & 0', (root/'results/tables/table_02.tex').read_text())

    def test_figure_03_annotation_responds_to_energy(self):
        data = rows('individual_fidelity.csv')
        # Modify a copy, not the experiment outputs. The new error must be computed.
        target = next(r for r in data if (r['loss'],r['K'],r['M'],r['arg_index'])==('squared-hinge','4','1','0'))
        target['min_qubo_energy']='0'
        with patch.object(figure_03,'rows',return_value=data), patch.object(figure_03,'save') as save:
            figure_03.main()
            fig=save.call_args.args[0]
            try:
                self.assertTrue(any('=9$' in t.get_text() for t in fig.axes[0].texts))
            finally:
                plt.close(fig)

    def test_figure_07_reads_optima_and_groups_coincident_lines(self):
        with patch.object(figure_07,'save') as save:
            figure_07.main()
            fig=save.call_args.args[0]
            try:
                labels=[line.get_label() for line in fig.axes[0].lines]
                self.assertTrue(any('MSE optimum / MAE' in label for label in labels))
                self.assertTrue(any(r'\times 2' in t.get_text() for t in fig.axes[0].texts))
            finally:
                plt.close(fig)

if __name__=='__main__':
    unittest.main()
