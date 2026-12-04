# Lift over a VCF between GRCh38 and T2T-CHM13

From the repository root, install the Python dependencies with
`python3 -m pip install -r requirements.txt`.

Start with a sorted, biallelic VCF or BCF in the source assembly. Use contig
names that match the chain and target resources. Use a fresh output filename
for each run. The tool adjusts `GT`; existing `INFO` and other `FORMAT`
annotations may be stale after liftover.

The two linked HPRC differences files use spaces in the `#CHROM` header.
Current cyvcf2 expects tab delimiters. Each human quickstart uses Bash,
gzip, and awk to repair that header once and keep a compressed working
copy. The source download and variant records are preserved.

## Lift over a VCF from GRCh38 to T2T-CHM13

Download the HPRC [GRCh38-to-CHM13 chain][to-hs1],
the [assembly differences in CHM13 coordinates][hs1-diffs], and the
[CHM13v2.0 target FASTA][hs1-fasta] into your working directory.

```bash
set -eo pipefail
gzip -dc chm13v2-grch38.sort.vcf.gz |
    awk 'BEGIN {OFS="\t"} /^#CHROM[[:space:]]/ {$1=$1} {print}' |
    gzip -1 > chm13v2-grch38.prepared.vcf.gz

python3 liftover_indels.py --input-vcf input.hg38.vcf.gz \
    --chain grch38-chm13v2.chain --target-fasta hs1.fa.gz \
    --ref-diffs-vcf chm13v2-grch38.prepared.vcf.gz --output-vcf lifted.hs1.bcf
```

## Lift over a VCF from T2T-CHM13 to GRCh38

Download the HPRC [CHM13-to-GRCh38 chain][to-hg38],
the [assembly differences in GRCh38 coordinates][hg38-diffs], and the
[GRCh38 target FASTA][hg38-fasta] into your working directory.

```bash
set -eo pipefail
gzip -dc grch38-chm13v2.sort.vcf.gz |
    awk 'BEGIN {OFS="\t"} /^#CHROM[[:space:]]/ {$1=$1} {print}' |
    gzip -1 > grch38-chm13v2.prepared.vcf.gz

python3 liftover_indels.py --input-vcf input.hs1.vcf.gz \
    --chain chm13v2-grch38.chain --target-fasta hg38.fa.gz \
    --ref-diffs-vcf grch38-chm13v2.prepared.vcf.gz --output-vcf lifted.hg38.bcf
```

The chain goes from source to target. The differences VCF is in **target**
coordinates, with the target reference as REF. The differences filenames
start with the target build, which reverses the order used in the chain name.

## Prepare the lifted output for downstream use

The lifted records use target coordinates, but the CLI copies the **source
VCF header**, including its contig lengths and any `##reference` line.
For example, after lifting to hs1, update the contig dictionary using the
target FASTA index. These commands use samtools and bcftools for
post-processing. Run them in the same working directory as the quickstart.

```sh
gzip -dc hs1.fa.gz > hs1.fa
samtools faidx hs1.fa
bcftools reheader --fai hs1.fa.fai -o lifted.hs1.reheader.bcf lifted.hs1.bcf
```

Use `hg38.fa.gz` and the corresponding output paths for the reverse
direction. The `--fai` option updates contigs and lengths. Inspect the
resulting header and update any source-specific `##reference` or assembly
metadata. Normalize the lifted records against the same target FASTA, sort
them before indexing, and remove or recompute allele-dependent annotations.

The [three reject files](../README.md#output-files) report the original
source positions and alleles. Keep their source-coordinate headers.

## Try a small example without genome downloads

The source VCF has a heterozygous deletion, `TC → T` at position 4. The
target has two extra bases before the aligned region and one extra A inside
the deletion. In target coordinates, the same alternate haplotype is
represented by `TAC → T` at position 6. Lifting back should restore the
original position, alleles, and genotype.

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
chrDemo 6 TAC T 0/1
chrDemo 4 TC T 0/1
```

[to-hs1]: https://s3-us-west-2.amazonaws.com/human-pangenomics/T2T/CHM13/assemblies/chain/v1_nflo/grch38-chm13v2.chain
[to-hg38]: https://s3-us-west-2.amazonaws.com/human-pangenomics/T2T/CHM13/assemblies/chain/v1_nflo/chm13v2-grch38.chain
[hs1-diffs]: https://s3-us-west-2.amazonaws.com/human-pangenomics/T2T/CHM13/assemblies/chain/v1_nflo/chm13v2-grch38.sort.vcf.gz
[hg38-diffs]: https://s3-us-west-2.amazonaws.com/human-pangenomics/T2T/CHM13/assemblies/chain/v1_nflo/grch38-chm13v2.sort.vcf.gz
[hs1-fasta]: https://hgdownload.soe.ucsc.edu/goldenPath/hs1/bigZips/hs1.fa.gz
[hg38-fasta]: https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz
