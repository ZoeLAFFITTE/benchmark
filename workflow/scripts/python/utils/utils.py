#!/usr/bin/env python
"""
Quelques fonctions utilitaires.
"""

import numpy as np
import networkx as nx


# def get_border_mask(faces, labels):
#     """
#     Compute a one-vertex-wide boundary mask between distinct basins.
#     """
#     mask = np.zeros(len(labels), dtype=bool)

#     for a, b in ((0, 1), (1, 2), (2, 0)):
#         va, vb = faces[:, a], faces[:, b]
#         diff = labels[va] != labels[vb]
#         lower = np.where(labels[va] < labels[vb], va, vb)
#         mask[lower[diff]] = True

#     return mask

def get_border_mask(faces, labels):
    """
    Compute a one-vertex-wide boundary mask between distinct basins.
    """
    mask = np.zeros(len(labels), dtype=bool)

    for a, b in ((0, 1), (1, 2), (2, 0)):
        va, vb = faces[:, a], faces[:, b]
        diff = labels[va] != labels[vb]

        mask[va[diff]] = True
        mask[vb[diff]] = True

    return mask


def binarize(n_vertices, indices):
    """Texture binaire (0/1) avec 1 aux sommets `indices`."""
    tex = np.zeros(n_vertices, dtype=np.int16)
    tex[np.asarray(indices, dtype=int)] = 1
    return tex


def get_basin_borders(white_mesh, indices):
    """Contour (1 sommet de large) d'une région sélectionnée."""
    labels = binarize(len(white_mesh.vertices), indices)
    border_mask = get_border_mask(white_mesh.faces, labels)
    return np.where(border_mask & (labels == 1))[0]


def build_basin_graph(
    basin,
    skeletons,
    edges,
    vertices,
    dpf,
):
    """
    Construit le graphe final d'un bassin à partir des plus courts
    chemins entre chaque extrémité et la cible de DPF minimal.

    Returns
    -------
    G_final : nx.Graph
        Graphe final reconstruit.
    """

    basin_vertices = np.flatnonzero(skeletons == basin)

    if len(basin_vertices) == 0:
        return None

    # Graphe initial
    basin_edges = edges[
        (skeletons[edges[:, 0]] == basin)
        & (skeletons[edges[:, 1]] == basin)
    ]

    G = nx.Graph()
    G.add_nodes_from(basin_vertices)

    for i, j in basin_edges:
        distance = np.linalg.norm(vertices[i] - vertices[j])
        G.add_edge(i, j, weight=distance)

    # Reconstruction du graphe final
    G_final = nx.Graph()

    for component in nx.connected_components(G):

        subgraph = G.subgraph(component)

        # Point isolé
        if len(component) == 1:
            G_final.add_node(next(iter(component)))
            continue

        # Extrémités
        endpoints = [
            node for node, degree in subgraph.degree()
            if degree == 1
        ]

        if not endpoints:
            G_final.add_nodes_from(component)
            G_final.add_edges_from(
                (u, v, subgraph[u][v])
                for u, v in subgraph.edges()
            )
            continue

        # Cible DPF minimale
        target = min(component, key=lambda node: dpf[node])

        # Chemins des extrémités vers la cible
        for endpoint in endpoints:

            path = nx.shortest_path(
                subgraph,
                source=endpoint,
                target=target,
                weight="weight",
            )

            G_final.add_nodes_from(path)

            for u, v in zip(path[:-1], path[1:]):
                G_final.add_edge(
                    u,
                    v,
                    weight=subgraph[u][v]["weight"],
                )

    return G_final


def segment_mesh(graph):
    """
    Segmente le squelette en morceaux reliant deux nœuds clés :
    feuille-bifurcation ou bifurcation-bifurcation.

    Les segments contenant un seul sommet sont ignorés.
    """

    if graph is None or graph.number_of_nodes() < 2:
        return []

    key_nodes = {
        node for node, degree in graph.degree()
        if degree != 2
    }

    segments = []
    visited_edges = set()

    for start in key_nodes:
        for neighbor in graph.neighbors(start):

            edge = tuple(sorted((start, neighbor)))

            if edge in visited_edges:
                continue

            segment = [start]
            previous, current = start, neighbor
            visited_edges.add(edge)

            while True:
                segment.append(current)

                if current in key_nodes:
                    break

                next_nodes = [
                    node for node in graph.neighbors(current)
                    if node != previous
                ]

                if len(next_nodes) != 1:
                    break

                next_node = next_nodes[0]
                edge = tuple(sorted((current, next_node)))

                if edge in visited_edges:
                    break

                visited_edges.add(edge)
                previous, current = current, next_node

            if len(segment) > 1:
                segments.append(segment)

    return segments


