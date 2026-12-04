"""Verify REF/ALT swaps through the CLI and decoded BCF output."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from cyvcf2 import VCF


CLI = Path(__file__).resolve().parents[1] / "liftover_indels.py"
HEADER = '##fileformat=VCFv4.2\n##contig=<ID=chr1,length=8>\n'
COLUMNS = '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO'


class GenotypeSwapTest(unittest.TestCase):
    def lift(self, input_text):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'target.fa').write_text('>chr1\nACGAACGT\n')
            (root / 'source.chain').write_text('chain 100 chr1 8 + 0 8 chr1 8 + 0 8 1\n8\n')
            (root / 'diffs.vcf').write_text(HEADER + COLUMNS + '\nchr1\t4\t.\tA\tT\t.\tPASS\t.\n')
            (root / 'input.vcf').write_text(input_text)
            subprocess.run(
                [sys.executable, str(CLI), '--input-vcf', 'input.vcf', '--target-fasta', 'target.fa',
                 '--chain', 'source.chain', '--ref-diffs-vcf', 'diffs.vcf',
                 '--output-vcf', 'out.bcf', '--quiet'],
                cwd=root, check=True, capture_output=True,
            )
            with VCF(str(root / 'out.bcf')) as reader:
                return [str(record).rstrip().split('\t') for record in reader]

    def test_mixed_ploidy_and_missing_alleles(self):
        before = ['./.', './1', '0/.', '1', '.', '0|1', '1|0/1', '0/0', '1/1']
        after = ['./.', './0', '1/.', '0', '.', '1|0', '0|1/0', '1/1', '0/0']
        samples = [f'S{i}' for i in range(len(before))]
        text = (HEADER + '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
                + COLUMNS + '\tFORMAT\t' + '\t'.join(samples)
                + '\nchr1\t4\t.\tT\tA\t.\tPASS\t.\tGT\t' + '\t'.join(before) + '\n')
        record, = self.lift(text)
        self.assertEqual(record[3:5], ['A', 'T'])
        self.assertEqual(record[9:], after)

    def test_sites_only_and_phased_split_calls(self):
        record, = self.lift(HEADER + COLUMNS + '\nchr1\t4\t.\tT\tA\t.\tPASS\t.\n')
        self.assertEqual(record[3:5], ['A', 'T'])
        text = (HEADER + '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
                + COLUMNS + '\tFORMAT\tS1\tS2\n'
                + 'chr1\t4\t.\tT\tA\t.\tPASS\t.\tGT\t1|0\t1|0\n'
                + 'chr1\t4\t.\tT\tC\t.\tPASS\t.\tGT\t0|1\t0|.\n')
        records = self.lift(text)
        flipped, = [record for record in records if record[3:5] == ['A', 'T']]
        self.assertEqual(flipped[9:], ['0|0', '0|.'])

    def test_unphased_split_calls_use_dosage(self):
        text = (HEADER + '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
                + COLUMNS + '\tFORMAT\tS1\tS2\tS3\tS4\tS5\n'
                + 'chr1\t4\t.\tT\tA\t.\tPASS\t.\tGT\t0/1\t0/1\t0|1\t0/1\t1/1\n'
                + 'chr1\t4\t.\tT\tC\t.\tPASS\t.\tGT\t0/1\t1/0\t1/0\t./1\t1/1\n')
        records = self.lift(text)
        flipped, = [record for record in records if record[3:5] == ['A', 'T']]
        self.assertEqual(flipped[9:], ['0/0', '0/0', '0/0', './.', './.'])
