# LiftoverIndel Nextflow module

The module takes a sample tuple `[meta, variants]` and a reference tuple
`[meta2, chain, target_fasta, ref_diffs]`. Use a value channel for a common
reference tuple when lifting multiple samples. The chain runs from source
to target, and the assembly differences file uses target coordinates.
For the HPRC differences VCFs, repair the space-delimited column header
before passing the working copy to Nextflow, as shown in the
[GRCh38/CHM13 quickstart](https://github.com/JosephLalli/LiftoverIndel/blob/0e196cf957ca800e2d4cc0c51546c48f039d3762/docs/quickstart.md).

Batch tasks use `--quiet` to skip interactive progress reporting.
The module produces a lifted BCF and three reject BCFs. Normalise and sort
the lifted records against the target FASTA before downstream use. Check
inherited annotations and the output header against the target reference.

```nextflow
include { LIFTOVERINDEL } from './modules/nf-core/liftoverindel/main'

workflow {
    samples = channel.of([[id: 'sample'], file('sample.hg38.bcf')])
    reference = channel.value([
        [id: 'hg38-to-hs1'],
        file('grch38-chm13v2.chain'),
        file('hs1.fa.gz'),
        file('chm13v2-grch38.prepared.vcf.gz')
    ])
    LIFTOVERINDEL(samples, reference)
}
```

## Run the module tests locally

From the repository root, install this checkout into a Python environment,
put it on PATH, and run the tests with Nextflow and nf-test available.

```sh
python -m pip install .
nf-test test modules/nf-core/liftoverindel/tests
```

The real test decodes all four BCFs and checks the lifted SNP, insertion,
and unrecoverable source record, including their genotypes. The stub test
checks the output filenames.

## Prepare the upstream submission

After Bioconda publishes the package, verify the Conda build and add the
Seqera container references resolved for the published package. Run the
module lint and nf-test checks in the nf-core/modules checkout before
opening an upstream pull request.
