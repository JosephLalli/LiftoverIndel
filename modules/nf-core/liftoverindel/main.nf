process LIFTOVERINDEL {
    tag "${meta.id}"
    label 'process_medium'

    conda "${moduleDir}/environment.yml"

    input:
    tuple val(meta), path(variants, stageAs: 'variants/*')
    tuple val(meta2), path(chain, stageAs: 'chain/*'), path(target_fasta, stageAs: 'target/*'), path(ref_diffs, stageAs: 'differences/*')

    output:
    tuple val(meta), path('*.lifted.bcf'), emit: lifted
    tuple val(meta), path('*.unliftable.bcf'), emit: unliftable
    tuple val(meta), path('*.multiple_overlaps.bcf'), emit: multiple_overlaps
    tuple val(meta), path('*.ref_seq_mismatches.bcf'), emit: ref_seq_mismatches
    tuple val("${task.process}"), val('liftoverindel'), eval('python -c "from importlib.metadata import version; print(version(\'liftoverindel\'))"'), topic: versions, emit: versions_liftoverindel

    when:
    task.ext.when == null || task.ext.when

    script:
    def args = task.ext.args ?: ''
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    liftoverindel \\
        ${args} \\
        --input-vcf "${variants}" \\
        --chain "${chain}" \\
        --target-fasta "${target_fasta}" \\
        --ref-diffs-vcf "${ref_diffs}" \\
        --threads ${task.cpus} \\
        --output-vcf "${prefix}.lifted.bcf"
    """

    stub:
    def prefix = task.ext.prefix ?: "${meta.id}"
    """
    touch "${prefix}.lifted.bcf" \\
        "${prefix}.lifted.unliftable.bcf" \\
        "${prefix}.lifted.multiple_overlaps.bcf" \\
        "${prefix}.lifted.ref_seq_mismatches.bcf"
    """
}
