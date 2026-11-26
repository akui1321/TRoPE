"""Reference-mesh connectivity and multi-scale diffusion features (Sec. 3.2)."""

import hashlib
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
import torch


def mesh_graph(num_vertices, faces):
    faces = np.asarray(faces, dtype=np.int64)
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError('Expected triangular faces [F, 3].')
    if faces.size and (faces.min() < 0 or faces.max() >= num_vertices):
        raise ValueError('Face index outside reference mesh.')
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    graph = sp.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
                          shape=(num_vertices, num_vertices)).tocsr()
    graph.setdiag(0)
    graph.eliminate_zeros()
    graph.data[:] = 1
    return graph


def spectral_features(num_vertices, faces, modes=16, min_component=16, clip=10.0,
                      cache_dir=None):
    """Return standardized eigenvectors, normalized eigenvalues and component IDs."""
    faces = np.asarray(faces, dtype=np.int64)
    key = hashlib.sha256(f'v2:{num_vertices}:{modes}:{min_component}:{clip}'.encode()
                         + faces.tobytes()).hexdigest()
    path = Path(cache_dir).expanduser() / f'{key}.npz' if cache_dir else None
    if path is not None and path.exists():
        with np.load(path) as data:
            return tuple(data[k] for k in ('phi', 'lam', 'component'))

    graph = mesh_graph(num_vertices, faces)
    _, labels = connected_components(graph, directed=False)
    phi = np.zeros((num_vertices, modes), dtype=np.float32)
    lam = np.zeros((num_vertices, modes), dtype=np.float32)
    component = np.full(num_vertices, -1, dtype=np.int64)
    for c, size in enumerate(np.bincount(labels)):
        if size < min_component:
            continue
        ids = np.flatnonzero(labels == c)
        adjacency = graph[ids][:, ids]
        degree = np.asarray(adjacency.sum(1)).ravel()
        inv = sp.diags(1 / np.sqrt(np.maximum(degree, 1)))
        laplacian = sp.eye(size, format='csr') - inv @ adjacency @ inv  # Eq. (5)
        count = min(modes + 1, size - 1)
        if size <= 512 or count >= size:
            values, vectors = np.linalg.eigh(laplacian.toarray())
            values, vectors = values[:count], vectors[:, :count]
        else:
            values, vectors = eigsh(2 * sp.eye(size) - laplacian, k=count,
                                     which='LA', v0=np.full(size, 1 / np.sqrt(size)),
                                     tol=1e-6)
            values = 2 - values
        order = np.argsort(values)[1:count]
        values = np.maximum(values[order], 0)
        vectors = vectors[:, order]
        vectors = (vectors - vectors.mean(0)) / np.maximum(vectors.std(0), 1e-12)
        vectors[:, values <= 1e-9] = 0
        positive = values[values > 1e-9]
        scale = np.median(positive) if len(positive) else 1.0
        phi[ids, :len(values)] = np.clip(vectors, -clip, clip)
        lam[ids, :len(values)] = values / max(scale, 1e-9)
        component[ids] = c
    lam[component < 0] = 0
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.npz', delete=False) as f:
            np.savez(f, phi=phi, lam=lam, component=component)
            temporary = f.name
        os.replace(temporary, path)
    return phi, lam, component


def surface_features(phi, lam, component, faces, face_ids=None):
    """Surface samples inherit the mean of their three corner features."""
    if face_ids is None:
        return phi, lam, component
    corners = np.asarray(faces)[np.asarray(face_ids).reshape(-1)]
    return phi[corners].mean(1), lam[corners].mean(1), component[corners[:, 0]]


def local_neighborhood(points, faces, num_vertices, face_ids=None, neighbors=16,
                       max_face_hops=8, vertex_hops=1):
    """Order local sources by mesh hops, then reference-space distance (A.2.4).

    Surface samples use the reference face graph (faces sharing an indexed edge).
    Full-mesh queries use the original vertex graph. Slot zero is the self-edge.
    """
    points = np.asarray(points)
    faces = np.asarray(faces, dtype=np.int64)
    if face_ids is None:
        graph = mesh_graph(num_vertices, faces)
        supports = np.arange(num_vertices)
        max_hops = vertex_hops
        if len(points) != num_vertices:
            raise ValueError('Full-mesh points must retain original vertex indexing.')
    else:
        supports = np.asarray(face_ids, dtype=np.int64).reshape(-1)
        max_hops = max_face_hops
        incidence = sp.coo_matrix((np.ones(faces.size),
                                   (np.repeat(np.arange(len(faces)), 3), faces.ravel())),
                                  shape=(len(faces), num_vertices)).tocsr()
        graph = (incidence @ incidence.T).tocsr()
        graph.data = (graph.data >= 2).astype(np.float64)
        graph.setdiag(0)
        graph.eliminate_zeros()
    sources = defaultdict(list)
    for i, support in enumerate(supports):
        sources[int(support)].append(i)
    indices = np.repeat(np.arange(len(points))[:, None], neighbors + 1, axis=1)
    hops = np.zeros_like(indices, dtype=np.float32)  # Missing slots are self-edges.
    for i, support in enumerate(supports):
        frontier, visited, candidate_hops, depth = {int(support)}, set(), {}, 0
        while frontier and depth <= max_hops and len(candidate_hops) < neighbors:
            for node in sorted(frontier):
                for j in sources.get(node, ()):
                    if j != i:
                        candidate_hops[j] = min(depth, candidate_hops.get(j, depth))
            visited.update(frontier)
            frontier = {int(j) for node in frontier
                        for j in graph.indices[graph.indptr[node]:graph.indptr[node + 1]]}
            frontier.difference_update(visited)
            depth += 1
        candidates = [(hop, float(np.square(points[j] - points[i]).sum()), j)
                      for j, hop in candidate_hops.items()]
        for slot, (hop, _, j) in enumerate(sorted(candidates)[:neighbors], 1):
            indices[i, slot], hops[i, slot] = j, hop
        hops[i, 0] = 0
    return indices, hops


def prepare_topology(reference, faces, points=None, face_ids=None, **config):
    """CPU preprocessing shared by training surface samples and inference vertices."""
    points = reference if points is None else points
    phi, lam, component = spectral_features(
        len(reference), faces, modes=config.get('modes', 16),
        min_component=config.get('min_component', 16), clip=config.get('spectral_clip', 10),
        cache_dir=config.get('cache_dir'))
    phi, lam, component = surface_features(phi, lam, component, faces, face_ids)
    neighbors, hops = local_neighborhood(points, faces, len(reference), face_ids,
                                          config.get('neighbors', 16),
                                          config.get('max_face_hops', 8),
                                          config.get('vertex_hops', 1))
    return {key: torch.from_numpy(value) for key, value in dict(
        phi=phi, lam=lam, component=component, neighbors=neighbors, hops=hops).items()}


def diffusion_features(phi, lam, taus=(0.25, 1, 4, 16)):
    """Eq. (6): exp(-tau * lambda), L2 normalization, then square root."""
    exponent = -lam.float().unsqueeze(-2) * lam.new_tensor(taus).view(-1, 1)
    exponent = exponent - exponent.amax(-1, keepdim=True)
    weights = exponent.exp()
    weights = weights / weights.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return phi.float().unsqueeze(-2) * weights.sqrt()


@torch.no_grad()
def topology_relation(query, key, query_component, key_component):
    """Eq. (7), returning [B, N, A]; cross-component/invalid pairs are neutral."""
    distances = []
    for scale in range(query.shape[-2]):
        q, k = query[:, :, scale].float(), key[:, :, scale].float()
        denominator = q.norm(dim=-1)[:, :, None] + k.norm(dim=-1)[:, None, :]
        distance = torch.cdist(q, k, compute_mode='donot_use_mm_for_euclid_dist')
        distances.append(distance / denominator.clamp_min(1e-6))
    relation = torch.stack(distances).mean(0)
    valid = ((query_component[:, :, None] >= 0)
             & (query_component[:, :, None] == key_component[:, None, :]))
    return relation.masked_fill(~valid, 0).clamp(0, 1)


@torch.no_grad()
def farthest_point_sample(points, count):
    batch, n, _ = points.shape
    count = min(count, n)
    if count <= 0:
        raise ValueError('At least one anchor is required.')
    if count == n:
        return torch.arange(n, device=points.device).expand(batch, -1)
    indices = torch.empty(batch, count, dtype=torch.long, device=points.device)
    distance = points.new_full((batch, n), float('inf'))
    farthest = torch.zeros(batch, dtype=torch.long, device=points.device)
    rows = torch.arange(batch, device=points.device)
    for i in range(count):
        indices[:, i] = farthest
        distance = torch.minimum(distance, (points - points[rows, farthest, None]).square().sum(-1))
        distance[rows[:, None], indices[:, :i + 1]] = -1
        farthest = distance.argmax(-1)
    return indices


def gather_points(value, indices):
    index = indices.reshape(*indices.shape, *([1] * (value.ndim - 2)))
    return value.gather(1, index.expand(*indices.shape, *value.shape[2:]))
