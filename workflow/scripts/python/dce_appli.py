import math
import numpy as np
import pandas as pd
import trimesh
import plotly.graph_objects as go
from scipy.spatial.distance import pdist
from scipy.signal import find_peaks
import potpourri3d as pp3d
import networkx as nx
import slam.io as sio
import slam.topology as stop
import slam.plot as splt
import slam.curvature as scurv


def build_submesh(mesh, indices, pro=False):
    """
    Retourne un sous-mesh propre à partir d'une sélection de vertices.
    """

    vertex_mapping = {old: new for new, old in enumerate(indices)}

    vertices = mesh.vertices[indices]

    faces = [
        [vertex_mapping[v] for v in face]
        for face in mesh.faces
        if all(v in vertex_mapping for v in face)
    ]

    return trimesh.Trimesh(vertices=vertices, faces=np.array(faces), process=pro)


def geodesic_matrix(solver, global_to_local, vertices, contour, cache):
    """
    Matrice (n, n) des distances géodésiques entre sommets du contour.
    Le cache de compute_dce est réutilisé : chaque ligne = un compute_distance.
    """
    n = len(contour)
    D = np.full((n, n), np.inf)

    for a_pos, u in enumerate(contour):
        for b_pos, v in enumerate(contour):
            if b_pos <= a_pos:
                continue
            d = length(solver, global_to_local, vertices, u, v, cache)
            D[a_pos, b_pos] = D[b_pos, a_pos] = d

    return D


def k_mean_contour(solver, global_to_local, vertices, contour, cache=None):
    """
    Calcule le coût DCE de chaque sommet du contour,
    en considérant tous les autres sommets comme successeur potentiel.

    Aucun sommet n'est effectivement supprimé.

    Retourne :
        k_mean : tableau de frame de dce.
    """

    if cache is None:
        cache = {}

    n = len(contour)

    if n < 3:
        return np.full(n, np.nan)

    # Matrice des distances géodésiques entre tous les sommets.
    D = geodesic_matrix(
        solver, global_to_local, vertices, contour, cache
    )

    k_mean = np.full(n, np.nan)

    for i in range(n):

        prev = (i - 1) % n

        # Distance entre le sommet précédent et i.
        a = D[prev, i]

        vals = []

        for j in range(n):

            # Exclusion des triplets dégénérés.
            if j == i or j == prev:
                continue

            # Distances géodésiques.
            b = D[i, j]
            c = D[prev, j]

            # Même limitation que dans le DCE.
            c = min(c, a + b)

            if not np.isfinite(a + b) or not np.isfinite(c):
                continue

            if c <= 0:
                continue

            # Coût DCE.
            k = (a + b) / np.sqrt(c)

            vals.append(k)

    return k_mean


def geodesic(solver, u, v, cache):
    """
    Calcule la distance géodésique entre deux sommets locaux
    à l'aide de Potpourri3D.

    Les distances calculées depuis un sommet source sont mises
    en cache pour éviter les calculs répétitifs.
    """

    if u not in cache:
        cache[u] = solver.compute_distance(int(u))

    return float(cache[u][v])


def length(solver, vertices, u, v, cache):
    """
    Calcule la distance géodésique entre deux sommets locaux.

    Si la distance géodésique n'est pas finie, utilise la
    distance euclidienne comme solution de secours.
    """

    distance = geodesic(solver, u, v, cache)

    if not np.isfinite(distance):
        distance = np.linalg.norm(vertices[u] - vertices[v])

    return float(distance)


def vertex_cost(solver, contour, segment_lengths, i, cache):
    """
    Calcule le coût de suppression d'un sommet du contour.

    Le coût dépend des longueurs géodésiques des deux segments
    adjacents et de la distance géodésique entre ses deux voisins.

    Returns
    -------
    cost : float
        Coût de suppression du sommet.

    gap : float
        Distance entre les deux voisins après suppression.
    """

    # Longueurs des segments adjacents
    previous_length = segment_lengths[i - 1]
    next_length = segment_lengths[i]

    # Distance géodésique entre les deux voisins
    previous_vertex = contour[i - 1]
    next_vertex = contour[(i + 1) % len(contour)]

    gap = geodesic(
        solver,
        previous_vertex,
        next_vertex,
        cache
    )

    # La nouvelle distance ne peut pas dépasser
    # la somme des deux segments existants
    gap = min(gap, previous_length + next_length)

    # Coût de suppression
    cost = (previous_length + next_length) / np.sqrt(gap)


def _face_components(adj, face_mask, n_faces):
    """Composantes connexes (par arête partagée) des faces sélectionnées."""
    keep = face_mask[adj[:, 0]] & face_mask[adj[:, 1]]

    G = nx.Graph()
    G.add_nodes_from(np.flatnonzero(face_mask))
    G.add_edges_from(adj[keep])

    lab = np.full(n_faces, -1, dtype=int)
    for k, comp in enumerate(nx.connected_components(G)):
        lab[list(comp)] = k
    return lab


def clean_region(mesh, region):
    """
    À partir d'un masque de sommets `region` :
    1. garde la plus grande composante connexe de faces,
    2. remplit les trous internes (composantes du complémentaire autres que la plus grande).
    Retourne un nouveau masque de sommets, ou None si région vide.
    """
    faces = mesh.faces
    adj = mesh.face_adjacency
    n_faces = len(faces)

    inside = region[faces].all(axis=1)
    if not inside.any():
        return None

    # 1. plus grande composante du bassin
    lab = _face_components(adj, inside, n_faces)
    ids, counts = np.unique(lab[inside], return_counts=True)
    inside = inside & (lab == ids[counts.argmax()])

    # 2. trous : le complémentaire a une grande composante ("dehors"),
    #    toutes les autres sont des trous à rattacher au bassin
    outside = ~inside
    lab_o = _face_components(adj, outside, n_faces)
    ids, counts = np.unique(lab_o[outside], return_counts=True)
    if len(ids) > 1:
        inside = ~(outside & (lab_o == ids[counts.argmax()]))

    new_region = np.zeros(len(mesh.vertices), dtype=bool)
    new_region[np.unique(faces[inside])] = True
    return new_region


if __name__ == "__main__":

    white_mesh = sio.load_mesh(snakemake.input.white_gii)
    dpf_star = sio.load_texture(snakemake.input.dpf_white_gii).darray[0]
    basins = sio.load_texture(snakemake.input.basins_white_gii).darray[0]

    sub = snakemake.wildcards.sub
    test = snakemake.wildcards.test
    side = snakemake.wildcards.side

    vertices = white_mesh.vertices
    faces = white_mesh.faces

    n_vertices = len(vertices)

    # DCE : simplification de chaque bassin
    results = []

    for label in np.unique(basins):
        
        if label in [0, -1]:
            continue

        # Région initiale du bassin
        indices = np.flatnonzero(basins == label)

        if len(indices) < 3:
            continue

        # Adaptation de la région au DPF
        threshold = np.quantile(dpf_star[indices], 0.25)

        # Masque binaire filtré
        region = np.zeros(n_vertices, dtype=bool)
        region[indices[dpf_star[indices] >= threshold]] = True

        # Nettoyage : plus grande composante + trous remplis
        region = clean_region(white_mesh, region)
        if region is None:
            continue

        indices = np.flatnonzero(region)   # indices recalculés après nettoyage
        if len(indices) < 3:
            continue

        # Sous-maillage et graphe
        basin = build_submesh(white_mesh, indices)
        graph_basin = build_graph(basin)

        boundaries = stop.mesh_boundary(basin)
        boundary = max(boundaries, key=len)
        n_boundary = len(boundary)
        if n_boundary < 3:
            continue

        solver = pp3d.MeshHeatMethodDistanceSolver(
            np.asarray(basin.vertices, dtype=np.float64),
            np.asarray(basin.faces, dtype=np.int32),
        )

        loop = max(stop.mesh_boundary(basin), key=len)
        pts = np.asarray(basin.vertices)[loop]
        contour = indices[loop]

        # # Calcul des K moyens
        k_values = k_mean_contour(
            solver,
            basin.vertices,
            contour
        )