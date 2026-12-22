import os
import trimesh
import networkx as nx
import numpy as np
import pandas as pd
import utils
import potpourri3d as pp3d
import plotly.graph_objects as go
import slam.io as sio
import slam.texture as stex
import slam.topology as stop
import slam.plot as splt
import plotly.express as px
import plotly.io as pio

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
        
        print(f"DEBUT LABEL: {label}")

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

        # Sous-maillage
        basin = build_submesh(white_mesh, indices)

        # Contour : plus grand bord du bassin (indices locaux)
        boundaries = stop.mesh_boundary(basin)
        if len(boundaries) == 0:
            continue

        contour = np.asarray(max(boundaries, key=len), dtype=int)
        if len(contour) < 3:
            continue

        #Centre : le centre du bord (le contour ouvert).
        #Axe Z (vers vous) : la normale du plan ajusté au bord, orientée du fond vers l'ouverture.
        #Axe Y (haut de l'image) : une même direction anatomique pour tous, projetée dans ce plan, pour éviter que les images tournent au hasard.

        # Récupération des coordonnées 3D des sommets du contour du bassin.
        rim = basin.vertices[contour]

        # Ajustement d'un plan aux points du contour.
        # center : centre du plan ajusté (point de référence du contour).
        # z      : vecteur normal au plan, correspondant à l'axe Z du futur repère.
        center, z = trimesh.points.plane_fit(rim)

        # Orientation de l'axe Z vers l'ouverture du bassin.
        # Le vecteur normal peut initialement pointer dans l'un ou l'autre sens.
        # On vérifie donc son orientation par rapport au centre de gravité du bassin.
        # Si nécessaire, on inverse le vecteur pour qu'il pointe du fond vers l'ouverture.
        if np.dot(center - basin.centroid, z) < 0:
            z = -z

        # Construction de l'axe Y à partir de la direction anatomique de référence
        # (axe Y global, correspondant à [0, 1, 0]).
        #
        # On retire à cette direction sa composante selon Z afin que Y soit
        # perpendiculaire à Z et appartienne au plan du contour.
        y = np.array([0.0, 1.0, 0.0]) - z[1] * z

        # Si la direction Y obtenue est trop petite, cela signifie que l'axe Y global
        # est presque parallèle à Z. On utilise alors l'axe Z global comme référence
        # alternative pour construire Y.
        if np.linalg.norm(y) < 0.2:
            y = np.array([0.0, 0.0, 1.0]) - z[2] * z

        # Normalisation de Y pour obtenir un vecteur unitaire.
        y /= np.linalg.norm(y)
        T = np.eye(4)
        # Construction de la matrice de rotation à partir des trois axes du nouveau repère :
        # X = Y × Z : garantit un repère orthogonal direct.
        # Y = direction anatomique de référence projetée dans le plan du contour.
        # Z = normale au plan du contour, orientée vers l'ouverture.
        #
        # Chaque ligne représente un axe du nouveau repère exprimé dans le repère initial.
        T[:3, :3] = np.vstack([np.cross(y, z), y, z])

        # Translation permettant de placer le centre du contour à l'origine (0, 0, 0).
        T[:3, 3] = -T[:3, :3] @ center
        basin.apply_transform(T)

        
        new_dpf = dpf_star[indices]

        plot = splt.plot_mesh(
            {
                "vertices": basin.vertices,
                "faces": basin.faces,
            },
            {
                "values": new_dpf,
                "mode": "vertex",
            },
            {
                "colorscale": "Turbo",
                "colorbar_label": "dpf*",
            },
            caption=False,
        )

        # Fermeture du contour pour relier le dernier sommet au premier
        rim = basin.vertices[contour]
        rim_closed = np.vstack([rim, rim[0]])

        plot.add_trace(
            go.Scatter3d(
                x=rim_closed[:, 0],
                y=rim_closed[:, 1],
                z=rim_closed[:, 2],

                mode="lines+markers",

                line=dict(
                    color="red",
                    width=6,
                ),

                marker=dict(
                    color="red",
                    size=1,
                ),

                showlegend=False,
                hoverinfo="skip",
            )
        )

        # ---------------------------------------------------------
        # Affichage des arêtes du maillage
        # ---------------------------------------------------------
        edge_vertices = basin.vertices[basin.edges_unique]

        coords = np.full((len(edge_vertices), 3, 3), np.nan)
        coords[:, :2, :] = edge_vertices

        plot.add_trace(
            go.Scatter3d(
                x=coords[:, :, 0].ravel(),
                y=coords[:, :, 1].ravel(),
                z=coords[:, :, 2].ravel(),
                mode="lines",
                line=dict(color="black", width=1),
                showlegend=False,
                hoverinfo="skip",
            )
        )

        # ---------------------------------------------------------
        # Adaptation automatique du cadrage à la taille du bassin
        # ---------------------------------------------------------

        # Cadrage : cube centré sur le bassin, avec 10 % de marge
        mid = basin.bounds.mean(axis=0)
        half = 1.1 * basin.extents.max() / 2
        zoom = 1.5

        plot.update_layout(
            margin=dict(l=0, r=0, t=0, b=0),
            scene=dict(
                xaxis=dict(range=[mid[0] - half, mid[0] + half], visible=False),
                yaxis=dict(range=[mid[1] - half, mid[1] + half], visible=False),
                zaxis=dict(range=[mid[2] - half, mid[2] + half], visible=False),
                aspectmode="manual",
                aspectratio=dict(x=zoom, y=zoom, z=zoom),
                camera=dict(
                    eye=dict(x=0, y=0, z=2),
                    center=dict(x=0, y=0, z=0),
                    up=dict(x=0, y=1, z=0),
                    projection=dict(type="orthographic"),
                ),
            ),
        )

        # ---------------------------------------------------------
        # Enregistrement du fichier PNG
        # ---------------------------------------------------------
        output_dir = (
            f"/envau/work/meca/users/2025_laffite.z/code/these/"
            f"benchmark/res/test_dce/derivatives/bdd/{test}/{side}/{sub}/"
        )

        os.makedirs(output_dir, exist_ok=True)

        output_file = os.path.join(
            output_dir,
            f"{sub}_{test}_{side}_basin-{int(label)}.png"
        )

        plot.write_image(
            output_file,
            format="png",
        ) #pip install -U kaleido

        print(f"FIN LABEL: {label}")