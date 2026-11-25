import re
from types import SimpleNamespace

WILDCARDS = {"sub", "test", "side", "sdist", "slen", "method_path"}


def resolve(template, variables, stack=(), keep=WILDCARDS):
    """Resolve {refs} recursively, preserving the wildcards listed in `keep`."""

    def replace(match):
        key = match.group(1)
        if key in keep:
            return "{" + key + "}"
        if key not in variables:
            raise KeyError(f"Unknown path variable: {key}")
        if key in stack:
            raise ValueError(f"Circular path reference: {key}")
        return resolve(str(variables[key]), variables, stack + (key,), keep)

    return re.sub(r"\{(\w+)\}", replace, str(template))


def resolve_tree(tree, variables, keep=WILDCARDS):
    if isinstance(tree, dict):
        return {k: resolve_tree(v, variables, keep) for k, v in tree.items()}
    if isinstance(tree, str):
        return resolve(tree, variables, keep=keep)
    return tree


def resolve_aliases(aliases, variables, keep=WILDCARDS):
    """Resolve directory aliases in dependency order."""
    current = dict(variables)
    for key, template in aliases.items():
        current[key] = resolve(template, current, keep=keep)
    return current


def to_namespace(tree):
    if isinstance(tree, dict):
        return SimpleNamespace(**{k: to_namespace(v) for k, v in tree.items()})
    return tree


OUTPUT_SECTIONS = (
    "preprocessing", "extraction", "postprocessing", "reproducibility",
    "statistics", "plots", "logs", "benchmarks",
)


def build_paths(config):
    variables = {
        **config,
        **config["mesh_types"],
        "session_test": config["sessions"]["test"],
        "session_retest": config["sessions"]["retest"],
    }

    # Input folders (séquentiel : raw_test dépend de data_dir, etc.)
    for key, value in config["input_folders"].items():
        variables[key] = resolve(value, variables)

    inputs = resolve_tree(config["inputs"], variables)

    d = config["directories"]
    aliases = {
        "root": d["root"],
        # RAW
        "raw_run": d["raw"]["run"],
        "preprocessing": d["raw"]["preprocessing"],
        "surfaces": d["raw"]["surfaces"],
        "textures": d["raw"]["textures"],
        "extraction": d["raw"]["extraction"],
        "skeletons": d["raw"]["skeletons"],
        "brainvisa": d["raw"]["brainvisa"],
        "postprocessing": d["raw"]["postprocessing"],
        "matching": d["raw"]["matching"],
        # SUBJECTS
        "subject_root": d["subjects"]["root"],
        "reproducibility": d["subjects"]["reproducibility"],
        "subject_statistics": d["subjects"]["statistics"],
        "subject_plots": d["subjects"]["plots"],
        "subject_plots_common": d["subjects"]["plots_common"],
        "subject_plots_method": d["subjects"]["plots_method"],
        # GROUP
        "group_root": d["group"]["root"],
        "group_statistics": d["group"]["statistics"],
        "group_plots": d["group"]["plots"],
        "group_plots_method": d["group"]["plots_method"],
    }
    output_sections = {k: config[k] for k in OUTPUT_SECTIONS}

    # --- Arbre générique : {method_path} reste un wildcard Snakemake ---
    generic_vars = resolve_aliases(aliases, variables)
    common = resolve_tree(output_sections, generic_vars)

    # --- Arbres par méthode : {method_path} est substitué ---
    keep = WILDCARDS - {"method_path"}
    methods = {}
    for name, method_path in config["methods"].items():
        current = resolve_aliases(
            aliases, {**variables, "method_path": method_path}, keep
        )
        methods[name] = resolve_tree(output_sections, current, keep)
        methods[name]["brainvisa"] = current["brainvisa"]
        methods[name]["skeletons_dir"] = current["skeletons"]

    return to_namespace({
        "root": generic_vars["root"],
        "inputs": inputs,
        "common": common,
        "methods": methods,
    })