rule trace:
    input:
        white_vtk=rules.fs_convert_gii_vtk.output.white_vtk,

    output:
        skeletons=TRACE.extraction.trace_bary,

    log: TRACE.logs.extraction.trace,

    benchmark: TRACE.benchmarks.extraction.trace,

    params:
        output_prefix=lambda wc: (
            f"{TRACE.skeletons_dir.format(sub=wc.sub, test=wc.test)}/{wc.sub}.{wc.side}"
        ),

    threads: 5

    singularity:
        CONTAINERS["trace"]

    message:
        "fundi extraction --> Trace() (sub={wildcards.sub}, side={wildcards.side}, test={wildcards.test})"

    shell:
        """
        time CurveExtraction \
            --inputSurface {input.white_vtk} \
            --outputCurve {params.output_prefix} \
            --nThreads {threads} \
            --sulcus --bary --noVtk \
            2>&1 | tee {log}
        """

# 2. Trace -> GIFTII ------------------------------------------------------------
rule trace_convert_scalar_gii:
    input:
        white_gii = rules.fs_convert_gii_vtk.input.white_gii,
        skeletons=rules.trace.output.skeletons,

    output:
        skeletons=TRACE.extraction.skeleton,
    
    log: TRACE.logs.extraction.trace_convert,

    conda: 
        ENVIRONMENTS["slam"]

    message:
        "postproc --> Trace/trace_convert_scalar_gii() (sub={wildcards.sub}, side={wildcards.side}, test={wildcards.test})",

    script:
        "../scripts/python/trace_convert_scalar_gii.py"