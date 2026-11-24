## 1. Mean curvature ----------------------------------------------------------
rule mindboggle_compute_mean_curvature:
    input:
        pial_vtk=rules.fs_convert_gii_vtk.output.pial_vtk,
    output:
        curv_pial_vtk=f"{OUT}/RAW/{{sub}}/{{test}}/02_extraction/Mindboggle/curvature/{{sub}}.{{side}}.pial.mean_curv.vtk",
    singularity:
        CONTAINERS["mindboggle"],
    
    log:f"{OUT}/RAW/{{sub}}/{{test}}/02_extraction/Mindboggle/logs/{{sub}}.{{side}}.compute_mean_curvature.log",

    benchmark:
        f"{OUT}/RAW/{{sub}}/{{test}}/02_extraction/Mindboggle/benchmarks/{{sub}}.{{side}}.compute_mean_curvature.benchmark.txt"
    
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


## 2. Travel depth ------------------------------------------------------------
rule mindboggle_compute_travel_depth:
    input:
        pial_vtk=rules.fs_convert_gii_vtk.output.pial_vtk

    output:
        depth_pial_vtk=f"{OUT}/RAW/{{sub}}/{{test}}/02_extraction/Mindboggle/depth/{{sub}}.{{side}}.pial.depth.vtk"

    singularity:
        CONTAINERS["mindboggle"]
    
    log: f"{OUT}/RAW/{{sub}}/{{test}}/02_extraction/Mindboggle/logs/{{sub}}.{{side}}.compute_travel_depth.log"

    benchmark:
        f"{OUT}/RAW/{{sub}}/{{test}}/02_extraction/Mindboggle/benchmarks/{{sub}}.{{side}}.compute_travel_depth.benchmark.txt"
    
    message :
        "preprocessing --> Mindboggle/compute_travel_depth() (sub={wildcards.sub}, side={wildcards.side}, test={wildcards.test})"

    shell:
        """
        /opt/vtk_cpp_tools/travel_depth/TravelDepthMain \
            {input.pial_vtk} \
            {output.depth_pial_vtk} \
            2>&1 | tee {log}
        """

## 3. Rescal depth ------------------------------------------------------------
rule mindboggle_compute_rescale_depth:
    input:
        depth_pial_vtk=rules.mindboggle_compute_travel_depth.output.depth_pial_vtk

    output:
        depth_pial_vtk_res=f"{OUT}/RAW/{{sub}}/{{test}}/02_extraction/Mindboggle/depth/{{sub}}.{{side}}.pial.depth_rescaled.vtk"
    
    params:
        output_prefix=lambda wc:
            f"{OUT}/RAW/{wc.sub}/{wc.test}/02_extraction/Mindboggle/depth/{wc.sub}.{wc.side}.pial.depth_rescaled"

    singularity:
        CONTAINERS["mindboggle"]
    
    log: f"{OUT}/RAW/{{sub}}/{{test}}/02_extraction/Mindboggle/logs/{{sub}}.{{side}}.compute_rescale_depth.log"

    benchmark:
        f"{OUT}/RAW/{{sub}}/{{test}}/02_extraction/Mindboggle/benchmarks/{{sub}}.{{side}}.compute_rescale_depth.benchmark.txt"
    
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

## 4. Depth depth threshold ---------------------------------------------------
rule mindboggle_compute_fundi:
    input:
        curv_pial_vtk=rules.mindboggle_compute_mean_curvature.output.curv_pial_vtk,
        depth_pial_vtk=rules.mindboggle_compute_travel_depth.output.depth_pial_vtk,
        depth_pial_vtk_res=rules.mindboggle_compute_rescale_depth.output.depth_pial_vtk_res,
    
    output:
        folds_pial_vtk=f"{OUT}/RAW/{{sub}}/{{test}}/02_extraction/Mindboggle/folds/{{sub}}.{{side}}.pial.folds.vtk",
        skeletons_vtk=f"{OUT}/RAW/{{sub}}/{{test}}/02_extraction/Mindboggle/skeletons/{{sub}}.{{side}}.skeletons.vtk",
    
    singularity:
        CONTAINERS["mindboggle"]
    
    log: f"{OUT}/RAW/{{sub}}/{{test}}/02_extraction/Mindboggle/logs/{{sub}}.{{side}}.compute_fundi.log"

    benchmark:
        f"{OUT}/RAW/{{sub}}/{{test}}/02_extraction/Mindboggle/benchmarks/{{sub}}.{{side}}.compute_fundi.benchmark.txt"
    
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
        curv_pial_gii=f"{OUT}/RAW/{{sub}}/{{test}}/02_extraction/Mindboggle/curvature/{{sub}}.{{side}}.pial.mean_curv.gii",
        depth_pial_gii=f"{OUT}/RAW/{{sub}}/{{test}}/02_extraction/Mindboggle/depth/{{sub}}.{{side}}.pial.depth.gii",
        depth_pial_gii_res=f"{OUT}/RAW/{{sub}}/{{test}}/02_extraction/Mindboggle/depth/{{sub}}.{{side}}.pial.depth_rescaled.gii",
        folds_pial_gii=f"{OUT}/RAW/{{sub}}/{{test}}/02_extraction/Mindboggle/folds/{{sub}}.{{side}}.pial.folds.gii",
        skeletons=f"{OUT}/RAW/{{sub}}/{{test}}/02_extraction/Mindboggle/skeletons/{{sub}}.{{side}}.skeletons.gii",

    conda: ENVIRONMENTS["slam"]

    log: f"{OUT}/RAW/{{sub}}/{{test}}/02_extraction/Mindboggle/logs/{{sub}}.{{side}}.convert_gii.log"

    message :
        "postproc--> Mindboggle/convert_gii() (sub={wildcards.sub}, side={wildcards.side}, test={wildcards.test})"

    script: "../scripts/python/mindboggle_convert_scalar_gii.py"