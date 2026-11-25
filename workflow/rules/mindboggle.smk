# 1. Mean curvature ----------------------------------------------------------
rule mindboggle_compute_mean_curvature:
    input:
        pial_vtk=rules.fs_convert_gii_vtk.output.pial_vtk,

    output:
        curv_pial_vtk=MINDBOGGLE.extraction.mindboggle.curvature_vtk,
    
    log: MINDBOGGLE.logs.extraction.mb_curvature,

    benchmark: MINDBOGGLE.benchmarks.extraction.mb_curvature
    
    singularity: CONTAINERS["mindboggle"],

    message :
        "preprocessing --> Mindboggle/compute_mean_curvature() (sub={wildcards.sub}, side={wildcards.side}, test={wildcards.test})"

    shell:
        """
        /opt/vtk_cpp_tools/curvature/CurvatureMain \
            -m 2 \
            -n 0.75 \
            {input.pial_vtk} \
            {output.curv_pial_vtk} \
            2>&1 | tee {log}
        """


# 2. Travel depth ------------------------------------------------------------
rule mindboggle_compute_travel_depth:
    input:
        pial_vtk=rules.fs_convert_gii_vtk.output.pial_vtk

    output:
        depth_pial_vtk=MINDBOGGLE.extraction.mindboggle.depth_vtk
    
    log: MINDBOGGLE.logs.extraction.mb_travel_depth

    benchmark: MINDBOGGLE.benchmarks.extraction.mb_travel_depth

    singularity: CONTAINERS["mindboggle"]
    
    message :
        "preprocessing --> Mindboggle/compute_travel_depth() (sub={wildcards.sub}, side={wildcards.side}, test={wildcards.test})"

    shell:
        """
        /opt/vtk_cpp_tools/travel_depth/TravelDepthMain \
            {input.pial_vtk} \
            {output.depth_pial_vtk} \
            2>&1 | tee {log}
        """

# 3. Rescal depth ------------------------------------------------------------
rule mindboggle_compute_rescale_depth:
    input:
        depth_pial_vtk=rules.mindboggle_compute_travel_depth.output.depth_pial_vtk

    output:
        depth_pial_vtk_res=MINDBOGGLE.extraction.mindboggle.depth_rescaled_vtk
    
    params:
        output_prefix=lambda wc: MINDBOGGLE.extraction.mindboggle.depth_rescaled_vtk.format(**wc).removesuffix(".vtk")
    
    log: MINDBOGGLE.logs.extraction.mb_rescale_depth

    benchmark: MINDBOGGLE.benchmarks.extraction.mb_rescale_depth

    singularity: CONTAINERS["mindboggle"]
    
    message :
        "preprocessing --> Mindboggle/compute_rescale_depth() (sub={wildcards.sub}, side={wildcards.side}, test={wildcards.test})"

    shell:
        """
        /opt/miniconda-latest/envs/mb/bin/python -u \
            scripts/python/mindboggle_compute_rescale_depth.py \
            {input.depth_pial_vtk} \
            {params.output_prefix} \
            2>&1 | tee {log}
        """

# 4. Depth depth threshold ---------------------------------------------------
rule mindboggle_compute_fundi:
    input:
        curv_pial_vtk=rules.mindboggle_compute_mean_curvature.output.curv_pial_vtk,
        depth_pial_vtk=rules.mindboggle_compute_travel_depth.output.depth_pial_vtk,
        depth_pial_vtk_res=rules.mindboggle_compute_rescale_depth.output.depth_pial_vtk_res,
    
    output:
        folds_pial_vtk=MINDBOGGLE.extraction.mindboggle.folds_vtk,
        skeletons_vtk=MINDBOGGLE.extraction.mindboggle.skeletons_vtk,

    log: MINDBOGGLE.logs.extraction.mb_fundi

    benchmark: MINDBOGGLE.benchmarks.extraction.mb_fundi
    
    singularity: CONTAINERS["mindboggle"]
    
    message :
        "fundi extraction --> Mindboggle() (sub={wildcards.sub}, side={wildcards.side}, test={wildcards.test})"
    
    shell:
        """
        /opt/miniconda-latest/envs/mb/bin/python -u \
            scripts/python/mindboggle_compute_folds.py \
            {input.curv_pial_vtk} \
            {input.depth_pial_vtk} \
            {input.depth_pial_vtk_res} \
            {output.folds_pial_vtk} \
            {output.skeletons_vtk} \
            2>&1 | tee {log}
        """


# 5. VTIK -> GIFTII ------------------------------------------------------------
rule mindboggle_convert_gii:
    input:
        white_gii=rules.fs_convert_gii_vtk.input.white_gii,
        curv_pial_vtk=rules.mindboggle_compute_mean_curvature.output.curv_pial_vtk,
        depth_pial_vtk=rules.mindboggle_compute_travel_depth.output.depth_pial_vtk,
        depth_pial_vtk_res=rules.mindboggle_compute_rescale_depth.output.depth_pial_vtk_res,
        folds_pial_vtk=rules.mindboggle_compute_fundi.output.folds_pial_vtk,
        skeletons_vtk=rules.mindboggle_compute_fundi.output.skeletons_vtk,

    output:
        curv_pial_gii=MINDBOGGLE.extraction.mindboggle.curvature_gii,
        depth_pial_gii=MINDBOGGLE.extraction.mindboggle.depth_gii,
        depth_pial_gii_res=MINDBOGGLE.extraction.mindboggle.depth_rescaled_gii,
        folds_pial_gii=MINDBOGGLE.extraction.mindboggle.folds_gii,
        skeletons=MINDBOGGLE.extraction.skeleton,
    
    log: MINDBOGGLE.logs.extraction.mb_convert_gii

    conda: ENVIRONMENTS["slam"]

    message :
        "postproc--> Mindboggle/convert_gii() (sub={wildcards.sub}, side={wildcards.side}, test={wildcards.test})"

    script: "../scripts/python/mindboggle_convert_scalar_gii.py"