import os
import networkx as nx
import numpy as np
import utils
import potpourri3d as pp3d
from scipy.spatial import cKDTree
import plotly.graph_objects as go
import slam.io as sio
import slam.texture as stex
import slam.plot as splt

# Seuils de pruning (relatifs au volume du maillage), définis dans le Snakefile.
DEFAULT_SEUIL_DIST = 0
DEFAULT_SEUIL_LEN = 0


# ---------------------------------------------------------------------------
# Helpers génériques
# ---------------------------------------------------------------------------


def binarize(n_vertices, indices):
    """Texture binaire (0/1) avec 1 aux sommets `indices`."""
    tex = np.zeros(n_vertices, dtype=np.int16)
    tex[np.asarray(indices, dtype=int)] = 1
    return tex


def get_basin_borders(white_mesh, indices):
    """Contour (1 sommet de large) d'une région sélectionnée."""
    labels = binarize(len(white_mesh.vertices), indices)
    border_mask = utils.get_border_mask(white_mesh.faces, labels)
    return np.where(border_mask & (labels == 1))[0]


def active_neighbors(ntex, neigh, v):
    """Voisins de v appartenant encore à l'objet (ntex != 0)."""
    nb = np.fromiter(neigh[v], dtype=int)
    return nb[ntex[nb] != 0]


def same_cc(active, neigh):
    """
    Teste si les sommets de `active` forment une seule composante connexe
    selon le voisinage `neigh` (parcours en largeur à partir du premier).
    """
    active = set(active)
    if not active:
        return True

    visited = {next(iter(active))}
    todo = list(visited)

    while todo:
        for nb in neigh[todo.pop()]:
            if nb in active and nb not in visited:
                visited.add(nb)
                todo.append(nb)

    return len(visited) == len(active)


def classify_vertex(ntex, neigh, v):
    """
    Règle de connectivité commune à l'érosion et au lissage.

    Retourne (statut, voisins_actifs), statut parmi :
      "isolated" : 0 voisin actif
      "tip"      : 1 seul voisin actif (pointe)
      "pinch"    : >= 2 voisins actifs non connectés entre eux (pont)
      "erodable" : >= 2 voisins actifs connectés entre eux
    """
    active = active_neighbors(ntex, neigh, v)

    if len(active) == 0:
        return "isolated", active
    if len(active) == 1:
        return "tip", active
    if not same_cc(active, neigh):
        return "pinch", active
    return "erodable", active


def erosion_neighbors(ntex, neigh, v):
    """Voisins actifs si le sommet est érodable, sinon None."""
    status, active = classify_vertex(ntex, neigh, v)
    return active if status == "erodable" else None


# ---------------------------------------------------------------------------
# Squelettisation par érosion asymétrique
# ---------------------------------------------------------------------------


def mesh_skeleton(
    white_mesh, neigh, indices, dist_tex, do_timesteps=False, verbose=False
):
    """
    Calcule le squelette d'un objet défini par une texture binaire
    sur une zone du maillage définie par `indices`.

    L'érosion est asymétrique : à chaque étape, le sommet du front
    ayant la plus petite valeur de `dist_tex` est traité en priorité.

    Returns
    -------
    out_tex : list ou ndarray
        Textures des étapes si `do_timesteps=True`, sinon texture finale.
    moments : list
        Textures décrivant les événements de chaque phase.
    curv_moments : list
        Textures décrivant le critère de filtrage des fronts.
    """
    indices = np.asarray(indices, dtype=int)
    dist_tex = np.asarray(dist_tex)

    ntex = binarize(len(dist_tex), indices)

    if verbose:
        print(f"Vertices du fold en entrée : {len(indices)}")

    front = set(get_basin_borders(white_mesh, indices))

    out_tex = []  # snapshots (optionnels)
    moments = []  # événements de chaque phase
    curv_moments = []  # critère de filtrage des fronts

    frozen = False
    phase = 0

    while not frozen:
        frozen = True

        if verbose:
            print(f"iter {phase}: front: {len(front)}")

        # SNAPSHOT ---------------------------------------------------------
        if do_timesteps:
            timestep = (ntex != 0).astype(np.int16) * 2
            if front:
                timestep[list(front)] = 1
            out_tex.append(timestep)

        ntex[list(front)] = 2

        # PRÉ-FILTRAGE DU FRONT --------------------------------------------
        curv_rejected, curv_accepted = [], []
        for v in front:
            (
                curv_rejected
                if classify_vertex(ntex, neigh, v)[0] != "erodable"
                else curv_accepted
            ).append(v)

        nfrontbis = (ntex != 0).astype(np.int16) * 2
        if curv_rejected:
            nfrontbis[curv_rejected] = 3
        if curv_accepted:
            nfrontbis[curv_accepted] = 1
        curv_moments.append(nfrontbis)

        # ÉROSION ------------------------------------------------------------
        # Même sélection que l'original : min() sur le set, pour préserver
        # l'ordre de traitement en cas d'égalité de dist_tex.
        frozen_points, eroded_points, new_front = [], [], []
        new_front_set = set()

        while front:
            v = min(front, key=dist_tex.__getitem__)
            front.remove(v)

            active = erosion_neighbors(ntex, neigh, v)

            if active is None:
                # Le sommet ne peut pas être érodé : il gèle.
                new_front.append(v)
                new_front_set.add(v)
                frozen_points.append(v)
                continue

            ntex[v] = 0
            eroded_points.append(v)
            frozen = False

            grown = [x for x in active if x not in front and x not in new_front_set]
            new_front.extend(grown)
            new_front_set.update(grown)

            if grown:
                ntex[grown] = 2
                front.update(grown)

        # TEXTURE DES ÉVÉNEMENTS DE LA PHASE --------------------------------
        nfront = (ntex != 0).astype(np.int16) * 2
        if frozen_points:
            nfront[frozen_points] = 3
        if eroded_points:
            nfront[eroded_points] = 4
        if new_front:
            nfront[new_front] = 1
        moments.append(nfront)

        front = set(new_front)
        phase += 1

    # TEXTURE FINALE ---------------------------------------------------------
    final_tex = (ntex != 0).astype(np.int16) * 2
    if front:
        final_tex[list(front)] = 1

    if do_timesteps:
        out_tex.append(final_tex)
        return out_tex, moments, curv_moments
    return final_tex, moments, curv_moments


# ---------------------------------------------------------------------------
# Vérification de la bordure
# ---------------------------------------------------------------------------


def get_simple_boundary(basin_vertices, white_mesh):
    """True si le contour du bassin n'est PAS une boucle simple."""
    basin_vertices = np.asarray(basin_vertices, dtype=int)
    labels = binarize(len(white_mesh.vertices), basin_vertices)

    # Faces entièrement incluses dans le bassin (lookup direct via labels,
    # équivalent et bien plus rapide que np.isin sur toutes les faces).
    faces = np.asarray(white_mesh.faces)
    basin_faces = faces[labels[faces].all(axis=1)]

    if len(basin_faces) == 0:
        print("⚠️ Bordure NON SIMPLE — aucune face dans le bassin.")
        return True

    edges = np.sort(
        np.concatenate(
            [basin_faces[:, [0, 1]], basin_faces[:, [1, 2]], basin_faces[:, [2, 0]]]
        ),
        axis=1,
    )
    unique_edges, counts = np.unique(edges, axis=0, return_counts=True)
    boundary_edges = unique_edges[counts == 1]

    G = nx.Graph()
    G.add_edges_from(boundary_edges)

    degrees = [d for _, d in G.degree()]
    n_components = nx.number_connected_components(G)

    simple_loop = (
        G.number_of_nodes() > 0
        and n_components == 1
        and all(d == 2 for d in degrees)
        and G.number_of_edges() == G.number_of_nodes()
    )

    if simple_loop:
        print("✅ Boucle simple.")
        return False

    print(
        f"⚠️ Bordure NON SIMPLE — sommets : {G.number_of_nodes()}, "
        f"arêtes : {G.number_of_edges()}, "
        f"composantes : {n_components}, "
        f"degrés : {sorted(set(degrees))}"
    )
    return True


# ---------------------------------------------------------------------------
# Graphe du squelette
# ---------------------------------------------------------------------------


def reconstruct_graph(white_mesh, skeleton, dpf_star):
    """Reconstruit le graphe du squelette et les chemins vers le pit."""
    skeletons = np.zeros(len(white_mesh.vertices), dtype=np.int8)
    skeletons[skeleton] = 1

    G_final = utils.build_basin_graph(
        basin=1,
        skeletons=skeletons,
        edges=white_mesh.edges_unique,
        vertices=white_mesh.vertices,
        dpf=dpf_star,
    )

    print("Squelette en entrée :", len(skeleton))

    if G_final is None or G_final.number_of_nodes() == 0:
        return None, np.array([], dtype=int), [], [], None, {}

    print("Composantes initiales :", nx.number_connected_components(G_final))
    print(
        "Composantes de taille :",
        sorted((len(c) for c in nx.connected_components(G_final)), reverse=True)[:10],
    )

    skeleton = np.array(sorted(G_final.nodes()), dtype=int)
    pit = min(skeleton, key=dpf_star.__getitem__)

    degrees = dict(G_final.degree())
    endpoints = [int(n) for n, d in degrees.items() if d == 1]
    bifurcations = [int(n) for n, d in degrees.items() if d >= 3]

    paths = {
        endpoint: nx.shortest_path(
            G_final, source=endpoint, target=pit, weight="weight"
        )
        for endpoint in endpoints
        if nx.has_path(G_final, endpoint, pit)
    }

    print("Nœuds G_final :", G_final.number_of_nodes())
    print("Arêtes G_final :", G_final.number_of_edges())
    print("Composantes G_final :", nx.number_connected_components(G_final))

    return G_final, skeleton, endpoints, bifurcations, pit, paths


# ---------------------------------------------------------------------------
# Pruning
# ---------------------------------------------------------------------------


def pruning(graph, white_mesh, min_dist=0, min_length=0):
    """
    Supprime les branches terminales courtes du squelette.

    Stage 1 : pour deux feuilles proches partageant une bifurcation,
              supprime la branche la plus courte.
    Stage 2 : supprime itérativement les branches terminales dont
              la longueur est inférieure au seuil min_length.

    Les composantes sans bifurcation sont conservées.
    """
    if graph is None or graph.number_of_nodes() == 0:
        return graph

    vertices = np.asarray(white_mesh.vertices)
    scale = np.cbrt(white_mesh.volume)
    dist_thresh = min_dist * scale
    length_thresh = min_length * scale

    pruned = graph.copy()

    def branch_length(branch):
        return sum(
            np.linalg.norm(vertices[u] - vertices[v])
            for u, v in zip(branch[:-1], branch[1:])
        )

    def terminal_branch(endpoint):
        """Branche terminale depuis une feuille, jusqu'à la 1re bifurcation."""
        if endpoint not in pruned or pruned.degree(endpoint) != 1:
            return [], None

        branch = [endpoint]
        previous, current = None, endpoint

        while pruned.degree(current) < 3:
            neighbors = [n for n in pruned.neighbors(current) if n != previous]
            if len(neighbors) != 1:
                return [], None
            previous, current = current, neighbors[0]
            branch.append(current)

        return branch[:-1], current

    def remove_branch(endpoint, branch, bif, stage, length):
        print(
            f"[Pruning {stage}] Endpoint: {endpoint} | "
            f"Bifurcation: {bif} | "
            f"Longueur supprimée: {length:.2f} mm"
        )
        pruned.remove_nodes_from(branch)

    # STAGE 1 : feuilles proches partageant une bifurcation ------------------
    if dist_thresh > 0:
        endpoints = np.asarray([n for n, d in pruned.degree() if d == 1], dtype=int)

        if len(endpoints) > 1:
            pairs = (
                cKDTree(vertices[endpoints])
                .query_pairs(dist_thresh, output_type="ndarray")
                .reshape(-1, 2)
            )

            solver = pp3d.MeshHeatMethodDistanceSolver(vertices, white_mesh.faces)

            close_pairs = sorted(
                (
                    solver.compute_distance(int(endpoints[i]))[int(endpoints[j])],
                    int(endpoints[i]),
                    int(endpoints[j]),
                )
                for i, j in pairs
            )

            for _, a, b in close_pairs:
                if a not in pruned or b not in pruned:
                    continue

                branch_a, bif_a = terminal_branch(a)
                branch_b, bif_b = terminal_branch(b)

                if not branch_a or not branch_b or bif_a != bif_b:
                    continue

                len_a = branch_length(branch_a)
                len_b = branch_length(branch_b)

                if len_a <= len_b:
                    remove_branch(a, branch_a, bif_a, 1, len_a)
                else:
                    remove_branch(b, branch_b, bif_b, 1, len_b)

    # STAGE 2 : suppression itérative des branches courtes -------------------
    removed = 0
    while True:
        changed = False
        for endpoint in [n for n, d in pruned.degree() if d == 1]:
            branch, bif = terminal_branch(endpoint)
            if not branch or bif is None:
                continue
            length = branch_length(branch)
            if length <= length_thresh:
                remove_branch(endpoint, branch, bif, 2, length)
                removed += 1
                changed = True
        if not changed:
            break

    print(
        f"Deuxième pruning terminé : {removed} branches supprimées "
        f"(seuil <= {length_thresh:.2f} mm)."
    )
    return pruned


# ---------------------------------------------------------------------------
# Sélection du fold et lissage de bordure
# ---------------------------------------------------------------------------


def smooth_border(white_mesh, neigh, indices, dpf_star):
    """
    Lisse la bordure : tant qu'un sommet de bordure est non érodable
    (isolé, pointe ou pont, selon classify_vertex), on le supprime.
    À la fin, tous les sommets de bordure sont érodables au départ.
    """
    ntex = binarize(len(white_mesh.vertices), indices)
    n_removed = 0

    while True:
        candidates = set(map(int, get_basin_borders(white_mesh, np.flatnonzero(ntex))))
        removed_this_pass = 0

        while candidates:
            # Même priorité que l'érosion : plus petit DPF d'abord.
            v = min(candidates, key=dpf_star.__getitem__)
            candidates.remove(v)

            if ntex[v] == 0:
                continue

            status, active = classify_vertex(ntex, neigh, v)
            if status == "erodable":
                continue

            ntex[v] = 0
            removed_this_pass += 1
            # Seuls ses voisins peuvent avoir changé de statut.
            candidates.update(map(int, active))

        n_removed += removed_this_pass
        if removed_this_pass == 0:  # point fixe
            break

    print(f"Lissage de bordure : {n_removed} sommet(s) supprimé(s).")
    return np.flatnonzero(ntex)


def select_fold(white_mesh, neigh, basin_indices, dpf_star):
    """
    Retourne (indices, seuil, ok).
    ok=False : aucun seuil ne donne de boucle simple, on renvoie le bassin
    initial.
    """
    dpf_fold = dpf_star[basin_indices]

    for q in np.linspace(0.25, 0.75, 50):
        threshold = np.quantile(dpf_fold, q)
        candidate = smooth_border(
            white_mesh, neigh, basin_indices[dpf_fold >= threshold], dpf_star
        )

        if len(candidate) == 0:
            break  # les seuils suivants seront encore plus sévères

        print(f"q={q:.3f} | seuil={threshold:.6f}")
        if not get_simple_boundary(candidate, white_mesh):
            return candidate, threshold, True

    print("⚠️ Aucune boucle simple trouvée : bordure initiale du bassin conservée.")
    return basin_indices, None, False


def select_fold_by_peeling(white_mesh, neigh, indices, dpf_star):
    """
    Alternative au seuillage DPF : on retire itérativement la couche de
    bordure du bassin (du contour vers le fond) et, à chaque étape, on lisse
    puis on teste si la bordure est une boucle simple.

    Retourne (indices, n_peels, ok).
    ok=False : le bassin est vidé sans obtenir de boucle simple,
    on renvoie le bassin initial.
    """
    current = np.asarray(indices, dtype=int)
    n_peels = 0

    while len(current) > 0:
        candidate = smooth_border(white_mesh, neigh, current, dpf_star)

        if len(candidate) == 0:
            break

        print(f"peel={n_peels} | sommets={len(candidate)}")
        if not get_simple_boundary(candidate, white_mesh):
            return candidate, n_peels, True

        # Pas de boucle simple : on retire la couche de bordure
        # du jeu courant et on recommence.
        border = get_basin_borders(white_mesh, current)
        if len(border) == 0:
            break
        current = np.setdiff1d(current, border)
        n_peels += 1

    return np.asarray(indices, dtype=int), n_peels, False


# ---------------------------------------------------------------------------
# algo principal
# ---------------------------------------------------------------------------
def main(white_mesh, dpf_star, basins, seuil_dist, seuil_len, do_pruning=True):

    neigh = white_mesh.vertex_neighbors

    labels_basins = np.unique(basins)
    print(labels_basins)
    vertices_dic = {label: np.where(basins == label)[0] for label in labels_basins}

    all_skeletons = np.zeros(len(dpf_star), dtype=bool)
    all_borders = np.zeros(len(dpf_star), dtype=np.int16)
    skeletons_per_basin = {}

    for label in labels_basins:
        print("\n" + "=" * 50)
        print(f"BASIN: {label}")
        print("=" * 50)

        print("\n" + "-" * 50)
        print("SELECTION DU FOLD : bordure initiale du bassin")
        print("-" * 50)

        indices_fold = vertices_dic[label]
        new_indices_fold, threshold_dpf, ok = select_fold(
            white_mesh, neigh, indices_fold, dpf_star
        )

        if ok:
            print(f"SEUIL DPF RETENU : {threshold_dpf:.6f}")
        else:
            print(
                "⚠️ Aucune boucle simple trouvée : "
                "bordure initiale du bassin conservée."
            )

        new_border = get_basin_borders(white_mesh, new_indices_fold)
        all_borders[new_border] = 1

        print("\n" + "-" * 50)
        print("ALGO PRINCIPAL : érosion")
        print("-" * 50)

        stex_front, _, _ = mesh_skeleton(white_mesh, neigh, new_indices_fold, dpf_star)
        skeleton = np.where(stex_front != 0)[0]

        print("\n" + "-" * 50)
        print("ALGO PRINCIPAL : reconstruct graph")
        print("-" * 50)

        graph, skeleton, endpoints, _, _, _ = reconstruct_graph(
            white_mesh, skeleton, dpf_star
        )

        if graph is None or graph.number_of_nodes() == 0:
            print(f"Basin {label}: graphe vide, skipping.")
            continue

        # Cas sans extrémité : cycles ou points isolés
        if len(endpoints) == 0:
            all_skeletons[skeleton] = True
            basin_sk = np.zeros(len(dpf_star), dtype=bool)
            basin_sk[skeleton] = True
            skeletons_per_basin[label] = basin_sk
            print(f"FIN BASIN: {label} (aucune extrémité)")
            continue

        pruned_graph = graph

        if do_pruning:
            print("\n" + "-" * 50)
            print("PRUNING : filtrage")
            print("-" * 50)
            if seuil_dist != 0 or seuil_len != 0:
                pruned_graph = pruning(
                    graph, white_mesh, min_dist=seuil_dist, min_length=seuil_len
                )

        print("\n" + "-" * 50)
        print(f"FIN BASIN: {label}")
        print("-" * 50)

        nodes = list(pruned_graph.nodes)
        all_skeletons[nodes] = True
        basin_sk = np.zeros(len(dpf_star), dtype=bool)
        basin_sk[nodes] = True
        skeletons_per_basin[label] = basin_sk

    print("\n" + "-" * 50)
    print("FIN: Sauvegarde des textures")
    print("-" * 50)

    return all_skeletons, skeletons_per_basin, all_borders


if __name__ == "__main__":

    def add_method_traces(per_basin, color, name):
        """Une trace par bassin (masque d'UN bassin -> basin=1),
        même couleur pour toute la méthode, une seule entrée de légende."""
        first = True
        for label in labels:
            sk = per_basin.get(label)
            if sk is None or not sk.any():
                continue
            trace = create_skeleton_trace(
                sk,
                white_mesh,
                1,
                dpf_star,
                method_name=name,
                color=color,
            )
            trace.name = name
            trace.showlegend = first
            first = False
            plot.add_trace(trace)

    def create_skeleton_trace(
        skeletons,
        white,
        basin,  # un seul label de bassin
        dpf,
        method_name,
        color,
        normal_offset=0.3,
    ):
        x, y, z = [], [], []
        vertices = white.vertices + normal_offset * white.vertex_normals
        edges = white.edges_unique

        G = utils.build_basin_graph(
            basin=basin,
            skeletons=skeletons.astype(np.int8),
            edges=edges,
            vertices=vertices,
            dpf=dpf,
        )
        if G is not None:
            for u, v in G.edges():
                points = vertices[[u, v]]
                x.extend(points[:, 0])
                y.extend(points[:, 1])
                z.extend(points[:, 2])
                x.append(None)
                y.append(None)
                z.append(None)

            for node, deg in G.degree():
                if deg == 0:
                    x.append(vertices[node, 0])
                    y.append(vertices[node, 1])
                    z.append(vertices[node, 2])
                    x.append(None)
                    y.append(None)
                    z.append(None)

        return go.Scatter3d(
            x=x,
            y=y,
            z=z,
            mode="lines+markers",
            line={"width": 10, "color": color},
            marker={"size": 2, "color": color},
            legendgroup=f"{method_name}",
            showlegend=True,
        )

    debug = snakemake.params.debog
    seuil_dist = getattr(snakemake.params, "seuil_dist", DEFAULT_SEUIL_DIST)
    seuil_len = getattr(snakemake.params, "seuil_len", DEFAULT_SEUIL_LEN)

    white_mesh = sio.load_mesh(snakemake.input.white_gii)
    dpf_star = sio.load_texture(snakemake.input.dpf_white_gii).darray[0]
    basins = sio.load_texture(snakemake.input.basins_white_gii).darray[0]

    sub = snakemake.wildcards.sub
    ses = snakemake.wildcards.test
    side = snakemake.wildcards.side

    print("=" * 70)
    print("CLASSICAL SFG EXTRACTION")
    print("=" * 70)

    # 1. Extraction classique (avec seuil DPF)
    skeletons, _, _ = main(
        white_mesh,
        dpf_star,
        basins,
        seuil_dist=seuil_dist,
        seuil_len=seuil_len,
        do_pruning=True,
    )

    sio.write_texture(
        stex.TextureND(darray=skeletons),
        snakemake.output.skeletons,
    )

    # test seuil et pruning
    if debug:
        out_file = f"../res/test_sfg/derivatives/subjects/{sub}/03_plots/test/{ses}.{sub}.{side}.plot_test_dpf.html"
        os.makedirs(os.path.dirname(out_file), exist_ok=True)

        print("=" * 70)
        print("CLASSICAL SFG EXTRACTION WITHOUT THRESHOLD")
        print("=" * 70)

        # 1. Extraction classique (avec seuil DPF)
        skeletons, skeletons_per_basin, borders = main(
            white_mesh,
            dpf_star,
            basins,
            seuil_dist=seuil_dist,
            seuil_len=seuil_len,
            do_pruning=False,
        )

        ###### EXTRACTION TEST
        print("=" * 70)
        print("DEBUG: SFG EXTRACTION WITHOUT THRESHOLD")
        print("=" * 70)

        neigh = white_mesh.vertex_neighbors
        labels_basins = np.unique(basins)
        vertices_dic = {label: np.where(basins == label)[0] for label in labels_basins}

        skeletons_b = np.zeros(len(dpf_star), dtype=bool)
        borders_b = np.zeros(len(dpf_star), dtype=np.int16)
        skeletons_per_basin_b = {}

        for label in labels_basins:
            print("\n" + "=" * 50)
            print(f"BASIN: {label}")
            print("=" * 50)

            print("\n" + "-" * 50)
            print("SELECTION DU FOLD : bordure initiale du bassin")
            print("-" * 50)

            indices_fold = vertices_dic[label]
            new_indices_fold = indices_fold
            ok = False

            dpf_fold = dpf_star[indices_fold]

            print("Selection by DPF level sweep, from basin min to basin max")
            dpf_min_b = dpf_fold.min()
            dpf_max_b = dpf_fold.max()

            # Du DPF min (bassin entier) jusqu'au DPF max (exclu : il ne
            # resterait que le/les sommets les plus profonds).
            for threshold_dpf in np.linspace(dpf_min_b, dpf_max_b, 200, endpoint=False):

                candidate = smooth_border(
                    white_mesh,
                    neigh,
                    indices_fold[dpf_fold >= threshold_dpf],
                    dpf_star,
                )

                if len(candidate) == 0:
                    break

                print(f"seuil={threshold_dpf:.6f} | sommets={len(candidate)}")

                if not get_simple_boundary(candidate, white_mesh):
                    new_indices_fold = candidate
                    ok = True
                    break

                if ok:
                    print(f"SEUIL DPF RETENU : {threshold_dpf:.6f}")
                else:
                    new_indices_fold = indices_fold
                    print(
                        "⚠️ Aucune boucle simple trouvée : "
                        "bordure initiale du bassin conservée."
                    )

            new_border = get_basin_borders(white_mesh, new_indices_fold)
            borders_b[new_border] = 1

            print("\n" + "-" * 50)
            print("ALGO PRINCIPAL : érosion")
            print("-" * 50)

            stex_front, _, _ = mesh_skeleton(
                white_mesh, neigh, new_indices_fold, dpf_star
            )
            skeleton = np.where(stex_front != 0)[0]

            print("\n" + "-" * 50)
            print("ALGO PRINCIPAL : reconstruct graph")
            print("-" * 50)

            graph, skeleton, endpoints, _, _, _ = reconstruct_graph(
                white_mesh, skeleton, dpf_star
            )

            if graph is None or graph.number_of_nodes() == 0:
                print(f"Basin {label}: graphe vide, skipping.")
                continue

            # Cas sans extrémité : cycles ou points isolés
            if len(endpoints) == 0:
                skeletons_b[skeleton] = True

                basin_sk = np.zeros(len(dpf_star), dtype=bool)
                basin_sk[skeleton] = True

                skeletons_per_basin_b[label] = basin_sk

                print(f"FIN BASIN: {label} (aucune extrémité)")
                continue

            pruned_graph = graph

            print("\n" + "-" * 50)
            print(f"FIN BASIN: {label}")
            print("-" * 50)

            nodes = list(pruned_graph.nodes)
            skeletons_b[nodes] = True

            basin_sk = np.zeros(len(dpf_star), dtype=bool)
            basin_sk[nodes] = True

            skeletons_per_basin_b[label] = basin_sk

        print("\n" + "-" * 50)
        print("FIN: Sauvegarde des textures")
        print("-" * 50)

    #### PLOTTING
    boundary = utils.get_border_mask(white_mesh.faces, basins).astype(int)
    dpf_min = float(np.min(dpf_star))
    dpf_max = float(np.max(dpf_star))
    dpf_boundary = dpf_star.copy()
    dpf_boundary[boundary == 1] = dpf_min

    plot = splt.plot_mesh(
        {
            "vertices": white_mesh.vertices,
            "faces": white_mesh.faces,
        },
        {
            "values": dpf_boundary,
            "mode": "vertex",
            "cmin": dpf_min,
            "cmax": dpf_max,
        },
        {
            "template": None,
            "colorscale": "Agsunset",
        },
        caption=False,
    )

    labels = np.unique(basins)

    # Avec seuil -> bleu
    add_method_traces(skeletons_per_basin, "blue", "with threshold")
    # Sans seuil -> rouge
    add_method_traces(skeletons_per_basin_b, "red", "without threshold")

    # ajout des bordures
    border_indices = np.asarray(np.flatnonzero(borders), dtype=int)
    border_indices_b = np.asarray(np.flatnonzero(borders_b), dtype=int)
    pts = (
        white_mesh.vertices[border_indices]
        + 0.3 * white_mesh.vertex_normals[border_indices]
    )
    pts_b = (
        white_mesh.vertices[border_indices_b]
        + 0.3 * white_mesh.vertex_normals[border_indices_b]
    )
    plot.add_trace(
        go.Scatter3d(
            x=pts[:, 0],
            y=pts[:, 1],
            z=pts[:, 2],
            mode="markers",
            marker={"size": 2, "color": "cyan"},
            name="borders with thr",
            legendgroup="borders",
            showlegend=True,
        )
    )
    plot.add_trace(
        go.Scatter3d(
            x=pts_b[:, 0],
            y=pts_b[:, 1],
            z=pts_b[:, 2],
            mode="markers",
            marker={"size": 2, "color": "pink"},
            name="borders no thr",
            legendgroup="borders",
            showlegend=True,
        )
    )

    plot.write_html(out_file)
    print(f"Individual plot saved: {out_file}")
