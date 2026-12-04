"""Regression tests for record counting and position grouping in the CLI."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from cyvcf2 import VCF


CLI = Path(__file__).resolve().parents[1] / "liftover_indels.py"


class RecordIterationTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.header = (
            '##fileformat=VCFv4.2\n'
            '##contig=<ID=chrA,length=8>\n'
            '##contig=<ID=chrB,length=8>\n'
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
            '#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tSAMPLE\n'
        )
        (self.directory / "target.fa").write_text(">chrA\nACGAACGT\n>chrB\nACGAACGT\n")
        (self.directory / "source.chain").write_text(
            "chain 100 chrA 8 + 0 8 chrA 8 + 0 8 1\n8\n\n"
            "chain 100 chrB 8 + 0 8 chrB 8 + 0 8 2\n8\n"
        )
        self.differences = [
            f"{chrom}\t4\t.\tA\tT\t.\tPASS\t.\tGT\t1/1\n" for chrom in ("chrA", "chrB")
        ]
        (self.directory / "diffs.vcf").write_text(self.header + "".join(self.differences))

    def run_liftover(self, records, *flags):
        (self.directory / "input.vcf").write_text(self.header + "".join(records))
        result = subprocess.run(
            [sys.executable, str(CLI), "--input-vcf", "input.vcf", "--output-vcf", "out.bcf",
             "--chain", "source.chain", "--ref-diffs-vcf", "diffs.vcf",
             "--target-fasta", "target.fa", *flags],
            cwd=self.directory, capture_output=True, text=True, check=True,
        )
        return result.stderr

    def test_equal_positions_on_different_contigs_flip_independently(self):
        records = [
            f"{chrom}\t4\t.\tT\tA\t.\tPASS\t.\tGT\t1/1\n" for chrom in ("chrA", "chrB")
        ]
        stderr = self.run_liftover(records)
        self.assertNotIn("Could not retrieve index file", stderr)
        with VCF(str(self.directory / "out.bcf")) as reader:
            observed = [(v.CHROM, v.POS, v.REF, v.ALT, v.genotypes[0][:2]) for v in reader]
        self.assertEqual(observed, [
            ("chrA", 4, "A", ["T"], [0, 0]),
            ("chrB", 4, "A", ["T"], [0, 0]),
        ])

    def test_empty_input_emits_readable_empty_outputs(self):
        self.run_liftover([], "--quiet")
        for suffix in ("", ".unliftable", ".multiple_overlaps", ".ref_seq_mismatches"):
            with self.subTest(suffix=suffix), VCF(str(self.directory / f"out{suffix}.bcf")) as reader:
                self.assertEqual(list(reader), [])


if __name__ == "__main__":
    unittest.main()
