"""Exercise the installed command and decode its BCF outputs."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from cyvcf2 import VCF


with TemporaryDirectory() as work:
    path = Path(work)
    (path / "target.fa").write_text(">chrDemo\nGGACGTCAGTACGATCGT\n")
    (path / "map.chain").write_text("chain 100 chrDemo 16 + 0 16 chrDemo 18 + 2 18 1\n16\n")
    header = "##fileformat=VCFv4.2\n##contig=<ID=chrDemo,length={length}>\n"
    columns = "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"
    (path / "diffs.vcf").write_text(header.format(length=18) + columns + "\n")
    (path / "source.vcf").write_text(
        header.format(length=16)
        + '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        + columns + "\tFORMAT\tSAMPLE\n"
        + "chrDemo\t4\t.\tT\tTA\t.\tPASS\t.\tGT\t0/1\n"
    )
    subprocess.run(
        ["liftoverindel", "--input-vcf", "source.vcf", "--ref-diffs-vcf", "diffs.vcf",
         "--chain", "map.chain", "--target-fasta", "target.fa", "--output-vcf", "lifted.bcf"],
        cwd=work, check=True,
    )
    with VCF(str(path / "lifted.bcf")) as result:
        record, = list(result)
        assert (record.CHROM, record.POS, record.REF, record.ALT) == ("chrDemo", 6, "T", ["TA"])
        assert record.genotypes == [[0, 1, False]]
    for reason in ["unliftable", "multiple_overlaps", "ref_seq_mismatches"]:
        with VCF(str(path / f"lifted.{reason}.bcf")) as rejects:
            assert list(rejects) == []
