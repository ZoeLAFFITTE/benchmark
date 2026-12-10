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


def convexity(vol_obj, vol_convex):
    """
    Calcule la convexité volumique d'un objet.
    Volume de l'objet / volume de son enveloppe convexe.
    Sa valeur est comprise entre 0 et 1.
    ==> La proportion de creux et de concavités. Si le bassin a beaucoup de bras ou de renfoncements, ce score baisse.
    ==> basin


    Parameters
    ----------
    vol_obj : float
        Volume de l'objet.
    vol_convex : float
        Volume de l'enveloppe convexe de l'objet.


    Returns
    -------
    _ : float
        Indicateur de convexité (vol_obj / vol_convex).
        Plus la valeur est proche de 1, plus l'objet est proche d'une forme convexe.
    """

    return vol_obj / vol_convex


def sphericity(vol_obj, surf_obj):
    """
    Calcule la sphéricité d'un objet, sphéricité de Wadell : 1 pour une sphère, < 1 sinon
    Compare la forme d'un objet à celle d'une sphère parfaite.
    ψ = π^(1/3) * (6V)^(2/3) / S
    où V est le volume de l'objet et S sa surface.
    ==> L'écart par rapport à une sphère parfaite (1 = sphère, proche de 0 = forme très étirée ou ramifiée).
     ==> basin

    Parameters
    ----------
    vol_obj : float
        Volume de l'objet.
    surf_obj : float
        Surface de l'objet.


    Returns
    -------
    psi : float
        Sphéricité de l'objet. Elle vaut 1 pour une sphère parfaite.
    """
    a = math.pi ** (1 / 3)
    b = (6 * vol_obj) ** (2 / 3)
    psi = (a * b) / surf_obj
    return psi


def packing(surf_obj, surf_convex):
    """
    Calcule l'indice de gyrification.
    Surface de l'objet / surface de son enveloppe convexe.
     ==> basin

    Parameters
    ----------
    surf_obj : float
        Surface de l'objet.
    surf_convex : float
        Surface de l'enveloppe convexe.


    Returns
    -------
    _: float
        Valeur du rapport surf_obj / surf_convex.
        Un résultat proche de 1 indique un objet dont la surface est proche
        de celle de son enveloppe convexe.
    """
    return surf_obj / surf_convex


def perimeter(obj):
    """
    Périmètre du contour d'un mesh triangulé ouvert :
    somme des longueurs 3D des arêtes appartenant à une seule face.
    ==> contour
    """
    # nombre de faces par arête unique
    counts = np.bincount(obj.edges_unique_inverse, minlength=len(obj.edges_unique))
    boundary = counts == 1

    boundaries = stop.mesh_boundary(obj)
    print(len(boundaries), [len(b) for b in boundaries])

    print(obj.edges_unique_length[boundary].sum())

    # longueurs déjà calculées par trimesh
    return obj.edges_unique_length[boundary].sum()


def closed_mesh(open_obj, closed_obj):
    # patch = faces ajoutées par la fermeture
    patch_faces = closed_obj.faces[len(open_obj.faces) :]
    surf = trimesh.Trimesh(closed_obj.vertices, patch_faces, process=False)
    surf.remove_unreferenced_vertices()

    return surf


def elongation_boundary(surf_closed, open_obj, closed_obj):
    """
    ER = diamètre du cercle de même aire / Lmax, calculé sur la fermeture.
    ==> contour
    """

    # Lmax : distance maximale entre deux sommets de l'enveloppe convexe
    surf_convex = surf_closed.convex_hull
    Lmax = pdist(surf_convex.vertices).max()
    #area_closed = surf_closed.area
    area_closed = closed_obj.area - open_obj.area

    return 2 * np.sqrt(area_closed / np.pi) / Lmax


def sinuosity(open_obj, surf_closed, closed_obj):
    """
    P / (2*sqrt(pi*A)) : 1 pour un cercle, > 1 sinon.
    P = périmètre du bord du mesh ouvert, A = aire de la fermeture.
    ==> contour
    """

    P = perimeter(open_obj)
    #A = surf_closed.area
    A = closed_obj.area - open_obj.area

    return P / (2 * np.sqrt(np.pi * A))


def curv_boundary(open_obj):
    """
    TC = somme des angles de déviation entre segments successifs du contour.
    Angle de déviation = angle entre le segment i et le segment i+1
    (0 = ligne droite).
    ==> contour
    """

    boundary_idx = max(stop.mesh_boundary(open_obj), key=len)
    pts = np.asarray(open_obj.vertices)[boundary_idx]

    # segments successifs (fermeture de la boucle)
    seg = np.roll(pts, -1, axis=0) - pts
    seg_next = np.roll(seg, -1, axis=0)

    # angle entre segment i et segment i+1
    dot = np.einsum("ij,ij->i", seg, seg_next)
    norms = np.linalg.norm(seg, axis=1) * np.linalg.norm(seg_next, axis=1)
    cos = np.clip(dot / norms, -1.0, 1.0)
    angles = np.arccos(cos)

    return angles


def inertia_shape(closed_obj):
    """
    Elongation et flatness à partir des moments principaux d'inertie
    ==> basin
    """
    comp, _ = trimesh.inertia.principal_axis(closed_obj.moment_inertia)
    c = np.sort(comp)  # c[0] <= c[1] <= c[2]

    elongation = c[2] / c[0]
    flatness = c[1] / c[0]

    return elongation, flatness


def shape_fractions(PC):
    """
    PC : (2, n) courbures principales des sommets (bassin ou contour).
    Retourne les fractions de classes de shapeIndex et de signe de K et H.

    -shapeIndex (Koenderink & van Doorn) : variable de type catégoriel
      codée en continu (cuvette, vallée, selle, crête, dôme). Sa distribution
      est souvent multimodale, donc sa moyenne est peu interprétable : une
      moyenne proche de 0 peut venir de 50 % de cuvettes et 50 % de dômes.
      Les fractions par classe décrivent directement la composition en
      formes de la région.
    - Courbure gaussienne K = k1 * k2 : seul son signe a un sens géométrique
      clair (K > 0 : dôme ou cuvette, K < 0 : selle). Sa valeur est bruitée
      et à queues lourdes, donc la fraction de K > 0 / K < 0 est plus stable
      que sa moyenne ou sa médiane.
    - Courbure moyenne H = (k1 + k2) / 2 : la fraction de H > 0 / H < 0 donne
      la proportion de surface convexe / concave (selon l'orientation des
      normales).

    Ces fractions sont sans unité et ne dépendent pas de la taille de la
    région : elles sont comparables entre bassins et entre sujets sans
    normalisation. Elles s'appliquent aussi bien au bassin (tous ses sommets)
    qu'au contour (sommets du bord).
    """
    KOENDERINK_CLASSES = {
        "cup":    (-1.0,  -5/8),
        "trough": (-5/8,  -3/8),
        "saddle": (-3/8,   3/8),
        "ridge":  ( 3/8,   5/8),
        "cap":    ( 5/8,   1.0),
    }
    k1, k2 = PC
    K = k1 * k2
    H = 0.5 * (k1 + k2)
    SI, _ = scurv.decompose_curvature(PC)

    out = {}
    for name, (lo, hi) in KOENDERINK_CLASSES.items():
        # la dernière classe inclut la borne haute (SI = 1)
        in_class = (SI >= lo) & ((SI <= hi) if name == "cap" else (SI < hi))
        out[f"frac_{name}"] = np.mean(in_class)

    out["gaussian_curv_pos"] = np.mean(K > 0)
    out["gaussian_curv_neg"] = np.mean(K < 0)
    out["mean_curv_pos"] = np.mean(H > 0)
    out["mean_curv_neg"] = np.mean(H < 0)
    return out



def curvature(open_obj, mesh, indices, PrincipalCurvatures=None):
    """
    Statistiques de courbure de open_obj, estimées par sommet avec slam
    (curvatures_and_derivatives, puis decompose_curvature), puis résumées.
    Les courbures sont estimées sur le mesh complet (`mesh`, moins de bruit
    qu'un sous-mesh dont le bord est peu fiable), puis restreintes aux
    sommets du bassin (`indices`).
    Les courbures sont normalisées par la taille du bassin (s = sqrt(aire))
    pour être sans unité et comparables entre sujets.

    Parameters
    ----------
    open_obj : trimesh.Trimesh
        Sous-mesh du bassin (sert à calculer l'aire pour la normalisation).
    mesh : trimesh.Trimesh
        Mesh complet (white_mesh) sur lequel la courbure est estimée.
    indices : array
        Indices dans `mesh` des sommets du bassin (ceux de build_submesh).
    PrincipalCurvatures : array (2, n_vertices), optionnel
        Courbures principales déjà calculées sur `mesh`. À fournir pour éviter
        de les recalculer à chaque bassin.

    Returns
    -------
    dict avec, pour chaque quantité, médiane / moyenne / écart-type :

    curvedness_* : C = sqrt((k1² + k2²) / 2), normalisée par s (sans unité).
        Intensité de la courbure, sans signe : 0 = plan, grand = surface
        très courbée ou plissée.

    mean_curv_* : H = (k1 + k2) / 2, normalisée par s (sans unité).
        Le signe indique le côté vers lequel la surface est bombée
        (convexe ou concave selon l'orientation des normales).
        la fraction de H>0 / H<0 donne la proportion convexe/concave.

    gaussian_curv_* : K = k1 * k2, normalisée par s² (sans unité).
        K > 0 : dôme ou cuvette, K < 0 : selle, K ≈ 0 : plan ou cylindre.
        Seul son signe a un sens géométrique clair (K>0 dôme/cuvette, K<0 selle)

    shapeIndex_* : indice de Koenderink & van Doorn, dans [-1, 1], sans unité.
        Type de forme indépendant de la taille : cuvette, vallée, selle,
        crête, dôme (signe selon la convention des normales, à vérifier
        sur une sphère). (cuvette, vallée, selle, crête, dôme).

    ==> basin
    """

    ###########################################################################
    # Estimations of principal curvatures (sur le mesh complet)
    if PrincipalCurvatures is None:
        PrincipalCurvatures, _, _= (
            scurv.curvatures_and_derivatives(mesh)
        )

    # restriction aux sommets du bassin
    PrincipalCurvatures = PrincipalCurvatures[:, indices]

    ###########################################################################
    # Gauss curvature from principal curvatures
    gaussian_curv = PrincipalCurvatures[0, :] * PrincipalCurvatures[1, :]

    ###########################################################################
    # Mean curvature from principal curvatures
    mean_curv = 0.5 * (PrincipalCurvatures[0, :] + PrincipalCurvatures[1, :])

    ###########################################################################
    # Decomposition into ShapeIndex and Curvedness
    # (Koenderink & van Doorn, Surface shape and curvature scales)
    shapeIndex, curvedness = scurv.decompose_curvature(PrincipalCurvatures)

    ###########################################################################
    # Normalisation par la taille : 1/L -> * s ; 1/L² -> * s²
    s = np.sqrt(open_obj.area)

    def clean(x):
        x = np.asarray(x, dtype=float)
        x[~np.isfinite(x)] = np.nan
        return x

    curvedness = clean(curvedness) * s
    mean_curv = clean(mean_curv) * s
    gaussian_curv = clean(gaussian_curv) * s**2
    shapeIndex = clean(shapeIndex)

    return {
        "curvedness_median": np.nanmedian(curvedness),
        "curvedness_mean": np.nanmean(curvedness),
        "curvedness_std": np.nanstd(curvedness),
        "mean_curv_median": np.nanmedian(mean_curv),
        "mean_curv_mean": np.nanmean(mean_curv),
        "mean_curv_std": np.nanstd(mean_curv),
        "gaussian_curv_median": np.nanmedian(gaussian_curv),
        "gaussian_curv_mean": np.nanmean(gaussian_curv),
        "gaussian_curv_std": np.nanstd(gaussian_curv),
        "shapeIndex_median": np.nanmedian(shapeIndex),
        "shapeIndex_mean": np.nanmean(shapeIndex),
        "shapeIndex_std": np.nanstd(shapeIndex),
    }


def boundary_curvature(open_obj, PrincipalCurvatures, indices):
    """
    Stats de k1, k2 et H le long du contour de open_obj.
    PrincipalCurvatures : sortie de scurv.curvatures_and_derivatives(white_mesh)[0]
                          (calculée UNE fois sur la surface complète)
    indices : indices dans white_mesh des sommets du bassin (ceux de build_submesh)
    ==> contour
    """
    # sommets du contour dans l'ordre, convertis en indices de white_mesh
    loop = max(stop.mesh_boundary(open_obj), key=len)
    idx = np.asarray(indices)[loop]

    k1 = PrincipalCurvatures[0, idx]
    k2 = PrincipalCurvatures[1, idx]
    H = 0.5 * (k1 + k2)

    # normalisation par la taille (1/L -> sans unité)
    s = np.sqrt(open_obj.area)

    # minima / maxima locaux du profil de H le long du contour
    n_max = len(find_peaks(H)[0])
    n_min = len(find_peaks(-H)[0])

    out = {"n_maxima": n_max, "n_minima": n_min}
    for name, x in (("k1", k1), ("k2", k2), ("H", H)):
        x = x * s
        out.update(
            {
                f"{name}_median": np.median(x),
                f"{name}_mean": x.mean(),
                f"{name}_std": x.std(),
                f"{name}_min": x.min(),
                f"{name}_max": x.max(),
            }
        )
    return out, H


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
    Calcule le coût DCE moyen de chaque sommet du contour,
    en considérant tous les autres sommets comme successeur potentiel.

    Aucun sommet n'est effectivement supprimé.

    Retourne :
        k_mean : tableau de taille n, aligné sur le contour.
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

        if vals:
            k_mean[i] = np.mean(vals)

    valid = k_mean[np.isfinite(k_mean)]
    if len(valid) == 0:
        return k_mean, np.nan, np.nan, np.nan, np.nan, np.nan

    mean_k_mean = np.mean(valid)
    k_std = np.std(valid)
    k_median = np.median(valid)
    k_min = np.min(valid)
    k_max = np.max(valid)    

    return k_mean, mean_k_mean, k_std, k_median, k_min, k_max


def build_geodesic_solver(vertices, faces, region):
    """
    Construit un solveur géodésique Potpourri3D
    sur toute la surface du bassin.
    """

    # Sélection des triangles dont les trois sommets
    # appartiennent au bassin.
    face_mask = region[faces].all(axis=1)
    faces_region = faces[face_mask]

    # Récupération des sommets utilisés dans ces triangles.
    used_vertices = np.unique(faces_region)

    # Correspondance entre indices globaux et indices locaux.
    global_to_local = np.full(len(vertices), -1, dtype=int)
    global_to_local[used_vertices] = np.arange(len(used_vertices))

    # Extraction des coordonnées des sommets du bassin.
    vertices_region = vertices[used_vertices].astype(np.float64)

    # Conversion des faces en indices locaux.
    faces_local = global_to_local[faces_region].astype(np.int32)

    # Création du solveur géodésique.
    solver = pp3d.MeshHeatMethodDistanceSolver(
        vertices_region,
        faces_local
    )

    return solver, global_to_local


def geodesic(solver, global_to_local, u, v, cache):
    """
    Distance géodésique entre deux sommets du bassin
    avec Potpourri3D.
    """

    # Conversion des indices globaux en indices locaux.
    u_local = global_to_local[u]
    v_local = global_to_local[v]

    # Vérification de l'appartenance au sous-maillage.
    if u_local == -1 or v_local == -1:
        return np.inf

    # Calcul des distances depuis u si nécessaire.
    if u_local not in cache:
        cache[u_local] = solver.compute_distance(int(u_local))

    # Distance géodésique entre u et v.
    return float(cache[u_local][v_local])


def length(solver, global_to_local, vertices, u, v, cache):
    """
    Calcule la distance géodésique entre deux sommets.
    """

    d = geodesic(solver, global_to_local, u, v, cache)

    # Distance euclidienne de secours si aucun chemin géodésique
    # valide n'est disponible.
    if not np.isfinite(d):
        return float(np.linalg.norm(vertices[u] - vertices[v]))

    return d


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


def angle_contour(solver, global_to_local, vertices, contour, cache=None):
    """
    Angle de déviation moyen de chaque sommet i du contour, en considérant
    toutes les combinaisons possibles (p, r) de sommet précédent et suivant.

    Pour chaque paire, les côtés du triangle (p, i, r) sont les distances
    géodésiques du solveur : a = d(p, i), b = d(i, r), c = d(p, r).
        cos(theta) = (a² + b² - c²) / (2ab)
    Déviation = 180° - theta (0° = ligne droite).

    Aucun sommet n'est effectivement supprimé.

    Retourne :
        angle_mean : tableau de taille n (degrés), aligné sur le contour,
        puis moyenne, écart-type, médiane, min, max de ce tableau.
    """

    if cache is None:
        cache = {}

    n = len(contour)

    if n < 3:
        return np.full(n, np.nan), np.nan, np.nan, np.nan, np.nan, np.nan

    # Matrice des distances géodésiques entre tous les sommets.
    D = geodesic_matrix(
        solver, global_to_local, vertices, contour, cache
    )

    angle_mean = np.full(n, np.nan)

    for i in range(n):

        # Sommets candidats (tous sauf i), avec des distances valides à i.
        idx = np.array([j for j in range(n) if j != i and np.isfinite(D[i, j]) and D[i, j] > 0])
        if len(idx) < 2:
            continue

        # Toutes les paires (p, r) avec p < r.
        pa, ra = np.triu_indices(len(idx), k=1)
        p, r = idx[pa], idx[ra]

        a = D[p, i]
        b = D[i, r]
        c = D[p, r]

        ok = np.isfinite(c)
        if not ok.any():
            continue
        a, b, c = a[ok], b[ok], c[ok]

        # Même limitation que dans le DCE (inégalité triangulaire).
        c = np.minimum(c, a + b)

        cos = (a**2 + b**2 - c**2) / (2 * a * b)
        theta = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))

        angle_mean[i] = np.mean(180.0 - theta)

    valid = angle_mean[np.isfinite(angle_mean)]
    if len(valid) == 0:
        return angle_mean, np.nan, np.nan, np.nan, np.nan, np.nan

    return (
        angle_mean,
        np.mean(valid),
        np.std(valid),
        np.median(valid),
        np.min(valid),
        np.max(valid),
    )


def contour_turning(mesh):
    """
    Retourne :
    - boundary_vertices : indices des sommets du contour
    - interior_angles : somme des angles intérieurs (radians)
    - turning_angles : angles de virage (radians)
    """
    F = mesh.faces

    # Identification des arêtes frontières
    counts = np.zeros(len(mesh.edges_unique), dtype=int)
    np.add.at(counts, mesh.faces_unique_edges.ravel(), 1)

    boundary_edges = mesh.edges_unique[counts == 1]
    boundary_vertices = np.unique(boundary_edges)

    # Somme des angles des triangles à chaque sommet
    theta = np.zeros(len(mesh.vertices))
    np.add.at(theta, F.ravel(), mesh.face_angles.ravel())

    # # Angles intérieurs et angles de virage
    # interior_angles = theta[boundary_vertices]
    # turning_angles = np.pi - interior_angles

    # Angles intérieurs et angles de virage en degrés
    interior_angles = np.degrees(theta[boundary_vertices])
    turning_angles = 180 - interior_angles

    return boundary_vertices, interior_angles, turning_angles


def compute_discrete_geodesic_curvature(mesh, region_mask, degrees=True):
    """
    Calcule la courbure géodésique discrète (kappa_g) et les angles (theta, beta)
    pour le contour d'une région définie sur un maillage 3D complet.
    
    Basé sur la formulation de Polthier & Schmies (konrad.pdf).
    
    Paramètres
    ----------
    mesh : trimesh.Trimesh
        Le maillage triangulé 3D complet (ex: white_mesh).
    region_mask : np.ndarray (bool)
        Masque booléen de taille (n_vertices,) indiquant les sommets de la région.
    degrees : bool, optionnel (par défaut True)
        Si True, renvoie les angles et la courbure en degrés. Sinon en radians.
        
    Retours
    -------
    results : dict
        - 'boundary_vertices' : ndarray (indices des sommets du contour)
        - 'kappa_g'           : ndarray (courbure géodésique discrète à chaque sommet du contour)
        - 'theta'             : ndarray (angle total au sommet sur l'ensemble du maillage 3D)
        - 'beta'              : ndarray (angle intérieur au sommet dans la région)
    """
    # 1. Angles de chaque coin de triangle sur le maillage complet (en radians)
    face_angles = mesh.face_angles  # Forme (n_faces, 3)
    
    # 2. Angle total theta(p) pour TOUS les sommets du maillage 3D complet
    theta_full = np.zeros(len(mesh.vertices), dtype=float)
    np.add.at(theta_full, mesh.faces.ravel(), face_angles.ravel())
    
    # 3. Identification des triangles de la région
    # Un triangle appartient à la région si ses 3 sommets font partie de la région
    faces_in_region_mask = region_mask[mesh.faces].all(axis=1)
    
    region_faces = mesh.faces[faces_in_region_mask]
    region_face_angles = face_angles[faces_in_region_mask]
    
    # 4. Angle intérieur beta(p) pour les triangles de la région
    beta_full = np.zeros(len(mesh.vertices), dtype=float)
    np.add.at(beta_full, region_faces.ravel(), region_face_angles.ravel())
    
    # 5. Identification des sommets du contour
    # Sommets qui appartiennent à la région ET qui touchent au moins une face extérieure
    outside_faces = mesh.faces[~faces_in_region_mask]
    boundary_vertices = np.intersect1d(
        np.unique(region_faces),
        np.unique(outside_faces)
    )
    
    # Extraction des angles aux sommets du contour
    theta_b = theta_full[boundary_vertices]
    beta_b = beta_full[boundary_vertices]
    # Calcul de base en radians (formule de Polthier & Schmies)
    kappa_g = np.pi - (2.0 * np.pi * beta_b / theta_b)
    
    # 6. Courbure géodésique discrète (Polthier & Schmies)
    # kappa_g = pi - (2 * pi * beta) / theta   [radians]
    # kappa_g = 180 - (360 * beta) / theta      [degrés]
    if degrees:
        theta_res = np.degrees(theta_b)
        beta_res = np.degrees(beta_b)
        kappa_g = np.degrees(kappa_g)  # Conversion directe ! kappa_g = 180.0 - (360.0 * beta_b / theta_b)
    else:
        theta_res = theta_b
        beta_res = beta_b
        kappa_g = np.pi - (2.0 * np.pi * beta_b / theta_b)
        
    return boundary_vertices, kappa_g, theta_res, beta_res


if __name__ == "__main__":
    np.set_printoptions(threshold=np.inf)

    white_mesh = sio.load_mesh(snakemake.input.white_gii)
    dpf_star = sio.load_texture(snakemake.input.dpf_white_gii).darray[0]
    basins = sio.load_texture(snakemake.input.basins_white_gii).darray[0]
    df_dce = pd.read_csv(snakemake.input.dce_tsv, sep="\t")

    sub = str(snakemake.wildcards.sub).strip()
    test = str(snakemake.wildcards.test).strip()
    side = str(snakemake.wildcards.side).strip()

    for col in ["subject", "side", "test"]:
        df_dce[col] = df_dce[col].astype(str).str.strip()

    df_dce = df_dce[
        (df_dce["subject"] == sub)
        & (df_dce["side"] == side)
        & (df_dce["test"] == test)
        & (df_dce["basin"].isin([7, 251, 296]))
    ]

    results = []

    mesh_area = white_mesh.area
    mesh_vol = white_mesh.volume
    mesh_hull = white_mesh.convex_hull
    IG = packing(mesh_area, mesh_hull.area)

    # Estimation des courbures principales
    PrincipalCurvatures, _, _ = (
        scurv.curvatures_and_derivatives(white_mesh)
    )

    def clean(x):
        x = np.asarray(x, dtype=float).copy()
        x[~np.isfinite(x)] = np.nan
        return x

    # Courbures calculées sur le mesh complet
    gaussian_curv_all = (
        PrincipalCurvatures[0, :] * PrincipalCurvatures[1, :]
    )

    mean_curv_all = 0.5 * (
        PrincipalCurvatures[0, :] + PrincipalCurvatures[1, :]
    )

    shapeIndex_all, curvedness_all = (
        scurv.decompose_curvature(PrincipalCurvatures)
    )

    # ---- Boucle sur les bassins ----

    for label, df_b in df_dce.groupby("basin"):

        label = int(label)

        if label <= 0:
            continue

        print(f"LABEL: {label}")

        # Même région que dans compute_dce
        threshold = float(df_b["dpf_threshold"].iloc[0])

        region = (basins == label) & (dpf_star >= threshold)
        region = clean_region(white_mesh, region)

        if region is None:
            print(f"basin {label}: région vide, ignoré")
            continue

        indices = np.flatnonzero(region)

        basin = build_submesh(white_mesh, indices)
        trimesh.repair.fix_normals(basin)

        print(basin.is_watertight)

        # Restriction aux sommets du bassin
        principal_curv = PrincipalCurvatures[:, indices]

        #######################################################################
        # Gaussian curvature
        gaussian_curv = clean(
            principal_curv[0, :] * principal_curv[1, :]
        )

        #######################################################################
        # Mean curvature
        mean_curv = clean(
            0.5 * (principal_curv[0, :] + principal_curv[1, :])
        )

        #######################################################################
        # ShapeIndex and Curvedness
        shapeIndex, curvedness = (
            scurv.decompose_curvature(principal_curv)
        )

        shapeIndex = clean(shapeIndex)
        curvedness = clean(curvedness)

        #######################################################################
        # Normalisation par la taille
        # Courbure : 1/L -> * s
        # Courbure gaussienne : 1/L² -> * s²

        s = np.sqrt(basin.area)

        curvedness_norm = curvedness * s
        mean_curv_norm = mean_curv * s
        gaussian_curv_norm = gaussian_curv * s**2
        shapeIndex_norm = shapeIndex.copy()

        #######################################################################
        # Extraction du contour du bassin

        loop = max(stop.mesh_boundary(basin), key=len)

        # Indices des sommets du contour dans le mesh original
        idx = indices[loop]

        #_, interior_angles, turning_angles = contour_turning(basin)
        _, kappa_g, theta_res, beta_res = compute_discrete_geodesic_curvature(white_mesh, region, degrees=True)

        #######################################################################
        # Courbures sur le contour du bassin
        # Valeurs non normalisées

        gaussian_curv_boundary = gaussian_curv[loop]
        mean_curv_boundary = mean_curv[loop]
        shapeIndex_boundary = shapeIndex[loop]
        curvedness_boundary = curvedness[loop]

        #######################################################################
        # Courbures normalisées sur le contour

        gaussian_curv_norm_boundary = gaussian_curv_norm[loop]
        mean_curv_norm_boundary = mean_curv_norm[loop]
        shapeIndex_norm_boundary = shapeIndex_norm[loop]
        curvedness_norm_boundary = curvedness_norm[loop]

        #######################################################################
        # Stockage des résultats

        # print("Interior angles:")
        # print("Min:", np.nanmin(interior_angles))
        # print("Max:", np.nanmax(interior_angles))
        # print("Negative:", np.sum(interior_angles < 0))

        # print("Turning angles:")
        # print("Min:", np.nanmin(turning_angles))
        # print("Max:", np.nanmax(turning_angles))

        # print("Face angles min:", np.min(basin.face_angles))
        # print("Face angles max:", np.max(basin.face_angles))

        results.append({
            "subject": sub,
            "test": test,
            "side": side,
            "basin": label,

            # Géométrie
            "mesh_area": mesh_area,
            "mesh_volume": mesh_vol,
            "IG": IG,
            "basin_area": basin.area,
            "basin_scale": s,

            # Indices des sommets
            "indices": indices,
            "boundary_indices": idx,

            #"interior_angles": interior_angles,
            #"turning_angles": turning_angles,
            "courb_geo": kappa_g,
            "angles_tot": theta_res,
            "angles_int": beta_res,

            # Courbures sur tout le bassin : non normalisées
            "gaussian_curv": gaussian_curv,
            "mean_curv": mean_curv,
            "shapeIndex": shapeIndex,
            "curvedness": curvedness,

            # Courbures sur tout le bassin : normalisées
            "gaussian_curv_norm": gaussian_curv_norm,
            "mean_curv_norm": mean_curv_norm,
            "shapeIndex_norm": shapeIndex_norm,
            "curvedness_norm": curvedness_norm,

            # Courbures sur le contour : non normalisées
            "gaussian_curv_boundary": gaussian_curv_boundary,
            "mean_curv_boundary": mean_curv_boundary,
            "shapeIndex_boundary": shapeIndex_boundary,
            "curvedness_boundary": curvedness_boundary,

            # Courbures sur le contour : normalisées
            "gaussian_curv_norm_boundary": gaussian_curv_norm_boundary,
            "mean_curv_norm_boundary": mean_curv_norm_boundary,
            "shapeIndex_norm_boundary": shapeIndex_norm_boundary,
            "curvedness_norm_boundary": curvedness_norm_boundary,
        })

        #générer la figure du mesh
        plot = splt.plot_mesh(
            {
                "vertices": basin.vertices,
                "faces": basin.faces,
            },
            None,
            None,
            caption=False,
        )

        edge_vertices = basin.vertices[
            basin.edges_unique
        ]
        coords = np.full(
            (len(edge_vertices), 3, 3),
            np.nan
        )
        coords[:, :2, :] = edge_vertices

        plot.add_trace(
            go.Scatter3d(
                x=coords[:, :, 0].ravel(),
                y=coords[:, :, 1].ravel(),
                z=coords[:, :, 2].ravel(),
                mode="lines",
                line={
                    "color": "black",
                    "width": 1,
                },
                showlegend=False,
            )
        )
        plot.write_html(f"/envau/work/meca/users/2025_laffite.z/code/these/benchmark/res/test_dce/derivatives/subjects/103818/02_statistics/dce/103818_{label}.html")

    pd.DataFrame(results).to_csv(f"/envau/work/meca/users/2025_laffite.z/code/these/benchmark/res/test_dce/derivatives/subjects/103818/02_statistics/dce/103818_basins.tsv", sep="\t", index=False)
