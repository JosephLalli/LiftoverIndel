# Lift over a VCF between GRCh38 and T2T-CHM13

From the repository root, install the Python dependencies with
`python3 -m pip install -r requirements.txt`.

Start with a sorted, biallelic VCF or BCF in the source assembly. Use contig
names that match the chain and target resources. Use a fresh output filename
for each run. The tool adjusts `GT`; existing `INFO` and other `FORMAT`
annotations may be stale after liftover.

## Lift over a VCF from GRCh38 to T2T-CHM13

Download the HPRC [GRCh38-to-CHM13 chain][to-hs1],
the [assembly differences in CHM13 coordinates][hs1-diffs], and the
[CHM13v2.0 target FASTA][hs1-fasta] into your working directory.

```sh
python3 liftover_indels.py --input-vcf input.hg38.vcf.gz \
    --chain grch38-chm13v2.chain --target-fasta hs1.fa.gz \
    --ref-diffs-vcf chm13v2-grch38.sort.vcf.gz --output-vcf lifted.hs1.bcf
```

## Lift over a VCF from T2T-CHM13 to GRCh38

Download the HPRC [CHM13-to-GRCh38 chain][to-hg38],
the [assembly differences in GRCh38 coordinates][hg38-diffs], and the
[GRCh38 target FASTA][hg38-fasta] into your working directory.

```sh
python3 liftover_indels.py --input-vcf input.hs1.vcf.gz \
    --chain chm13v2-grch38.chain --target-fasta hg38.fa.gz \
    --ref-diffs-vcf grch38-chm13v2.sort.vcf.gz --output-vcf lifted.hg38.bcf
```

The chain goes from source to target. The differences VCF is in **target**
coordinates, with the target reference as REF. The differences filenames
start with the target build, which reverses the order used in the chain name.

Review the three reject files described in the [README](../README.md#output-files).
Before downstream use, normalize and sort the lifted records against the
target reference, check the header against that reference, and recalculate
or remove annotations that depend on REF and ALT.

## Try a small example without genome downloads

The synthetic example moves a heterozygous SNP from position 4 to position
6 on the same contig. The differences files are empty within the aligned
region and contain only headers.

```sh
cd examples/minimal
out_dir=$(mktemp -d)
python3 ../../liftover_indels.py --input-vcf input.vcf \
    --chain source-to-target.chain --target-fasta target.fa \
    --ref-diffs-vcf target-diffs.vcf --output-vcf "$out_dir/forward.vcf"
python3 ../../liftover_indels.py --input-vcf "$out_dir/forward.vcf" \
    --chain target-to-source.chain --target-fasta source.fa \
    --ref-diffs-vcf source-diffs.vcf --output-vcf "$out_dir/reverse.vcf"
awk '!/^#/ {print $1, $2, $4, $5, $10}' "$out_dir/forward.vcf" "$out_dir/reverse.vcf"
```

Expected output, in forward then reverse order:

```text
chrDemo 6 T A 0/1
chrDemo 4 T A 0/1
```

[to-hs1]: https://s3-us-west-2.amazonaws.com/human-pangenomics/T2T/CHM13/assemblies/chain/v1_nflo/grch38-chm13v2.chain
[to-hg38]: https://s3-us-west-2.amazonaws.com/human-pangenomics/T2T/CHM13/assemblies/chain/v1_nflo/chm13v2-grch38.chain
[hs1-diffs]: https://s3-us-west-2.amazonaws.com/human-pangenomics/T2T/CHM13/assemblies/chain/v1_nflo/chm13v2-grch38.sort.vcf.gz
[hg38-diffs]: https://s3-us-west-2.amazonaws.com/human-pangenomics/T2T/CHM13/assemblies/chain/v1_nflo/grch38-chm13v2.sort.vcf.gz
[hs1-fasta]: https://hgdownload.soe.ucsc.edu/goldenPath/hs1/bigZips/hs1.fa.gz
[hg38-fasta]: https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz
