include { LIFTOVERINDEL } from '../main'

process DECODE_BCFS {
    conda "${moduleDir}/../environment.yml"

    input:
    path lifted
    path unliftable
    path multiple_overlaps
    path ref_seq_mismatches

    output:
    path 'records.tsv'

    script:
    """
    python - <<'PY' > records.tsv
    from pathlib import Path
    from cyvcf2 import VCF

    for path in sorted(Path('.').glob('*.bcf')):
        print(path.name)
        with VCF(str(path)) as variants:
            for variant in variants:
                fields = str(variant).rstrip().split('\t')
                print('\t'.join(fields[i] for i in (0, 1, 3, 4, 9)))
    PY
    """

    stub:
    """
    touch records.tsv
    """
}

workflow CHECK_LIFTOVER {
    take:
    samples
    references

    main:
    LIFTOVERINDEL(samples, references)
    DECODE_BCFS(
        LIFTOVERINDEL.out.lifted.map { meta, bcf -> bcf },
        LIFTOVERINDEL.out.unliftable.map { meta, bcf -> bcf },
        LIFTOVERINDEL.out.multiple_overlaps.map { meta, bcf -> bcf },
        LIFTOVERINDEL.out.ref_seq_mismatches.map { meta, bcf -> bcf }
    )

    emit:
    records = DECODE_BCFS.out
    lifted = LIFTOVERINDEL.out.lifted
    unliftable = LIFTOVERINDEL.out.unliftable
    multiple_overlaps = LIFTOVERINDEL.out.multiple_overlaps
    ref_seq_mismatches = LIFTOVERINDEL.out.ref_seq_mismatches
    versions_liftoverindel = LIFTOVERINDEL.out.versions_liftoverindel
}
