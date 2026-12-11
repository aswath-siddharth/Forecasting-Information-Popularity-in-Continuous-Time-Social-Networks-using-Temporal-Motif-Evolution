"""Local GraphWave signatures and training-only global SVD embeddings for CasFT."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sparse
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import randomized_svd
import torch


def global_embeddings(cascades, dimension: int = 40, seed: int = 0):
    """Build undirected user interaction graph strictly from training cascades (zero leakage)."""
    index: dict[str, int] = {}
    rows: list[int] = []
    columns: list[int] = []
    for cascade in cascades:
        for path, _ in cascade.events:
            for node in path[-2:]:
                if node not in index:
                    index[node] = len(index)
            if len(path) > 1 and path[-1] != path[-2]:
                u, v = index[path[-1]], index[path[-2]]
                rows.extend((u, v))
                columns.extend((v, u))

    n = len(index)
    if n == 0 or not rows:
        return index, np.zeros((max(n, 1), dimension), dtype=np.float32), {"nodes": n, "edges": 0}

    adjacency = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, columns)), shape=(n, n)
    )
    del rows, columns
    adjacency.data.fill(1)
    transition = normalize(adjacency, norm="l1", axis=1, copy=False)
    negative = np.asarray(transition.sum(0)).ravel() ** 0.75
    negative = np.maximum(negative, 1e-12)
    negative /= negative.sum()
    transition.data = np.log(np.maximum(transition.data, 1e-12)) - np.log(negative[transition.indices])
    rank = min(dimension, n)
    vectors, singular_values, _ = randomized_svd(transition, n_components=rank, n_iter=5, random_state=seed)
    vectors = normalize(vectors * np.sqrt(np.maximum(singular_values, 0.0)), copy=False)
    vectors[np.diff(adjacency.indptr) == 0] = 0
    if rank < dimension:
        vectors = np.pad(vectors, ((0, 0), (0, dimension - rank)))
    return index, vectors.astype(np.float32, copy=False), {"nodes": n, "edges": int(adjacency.nnz // 2)}


@torch.no_grad()
def local_wavelet_embeddings(
    cascades,
    observation: float,
    device: torch.device,
    local_dim: int = 40,
    batch_size: int = 32,
    max_seq: int = 100,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Compute GPU-accelerated Chebyshev GraphWave local embeddings (40-D) + normalized times."""
    order = 30
    nb_filters = 2
    n_time_pts = max(1, local_dim // (2 * nb_filters))  # 40 // 4 = 10
    grid = torch.cos(
        (2 * torch.arange(1, order + 1, device=device, dtype=torch.float64) - 1) * torch.pi / (2 * order)
    )
    basis = [torch.ones_like(grid), grid]
    for _ in range(order - 1):
        basis.append(2 * grid * basis[-1] - basis[-2])
    basis_t = torch.stack(basis)
    time_points = torch.linspace(0, 100, n_time_pts, device=device, dtype=torch.float64)
    scales_base = -torch.log(torch.tensor([0.95, 0.80], device=device, dtype=torch.float64))[None]

    local_features: list[torch.Tensor] = []
    norm_times: list[torch.Tensor] = []
    obs_denom = max(float(observation), 1.0)

    for start in range(0, len(cascades), batch_size):
        batch = [cascade.events[:max_seq] for cascade in cascades[start : start + batch_size]]
        node_lists = [
            list(dict.fromkeys(node for path, _ in events for node in path[-2:]))
            for events in batch
        ]
        sizes = torch.tensor([max(1, len(nodes)) for nodes in node_lists], device=device)
        n = int(sizes.max())
        adjacency = np.zeros((len(batch), n, n), dtype=np.float64)
        indices: list[list[int]] = []
        times: list[list[float]] = []

        for i, (events, nodes) in enumerate(zip(batch, node_lists)):
            index = {node: j for j, node in enumerate(nodes)}
            indices.append([index[path[-1]] for path, _ in events])
            times.append([max(0.0, min(1.0, float(arrived) / obs_denom)) for _, arrived in events])
            for path, arrived in events:
                if len(path) > 1 and path[-1] != path[-2]:
                    u, v = index[path[-1]], index[path[-2]]
                    w = max(0.0, 1.0 - float(arrived) / obs_denom)
                    adjacency[i, u, v] = adjacency[i, v, u] = w

        adj_t = torch.as_tensor(adjacency, device=device)
        degree = adj_t.sum(-1)
        inverse = torch.where(degree > 1e-10, degree.rsqrt(), 0.0)
        operator = -inverse[:, :, None] * adj_t * inverse[:, None, :]
        scales = scales_base * (sizes[:, None].double() / 2.0).sqrt()
        coefficients = 2.0 / order * (torch.exp(-scales[:, :, None] * (grid + 1.0)) @ basis_t.T)
        coefficients[:, :, 0] /= 2.0

        previous = torch.eye(n, device=device, dtype=torch.float64).expand(len(batch), n, n)
        current = operator
        heat = coefficients[:, :, 0, None, None] * previous[:, None]
        heat = heat + coefficients[:, :, 1, None, None] * current[:, None]
        for k in range(2, order + 1):
            following = 2.0 * operator.bmm(current) - previous
            heat = heat + coefficients[:, :, k, None, None] * following[:, None]
            previous, current = current, following

        heat = torch.where(heat > (1e-4 / sizes)[:, None, None, None], heat, 0.0)
        angles = heat[..., None] * time_points
        valid_rows = (torch.arange(n, device=device)[None] < sizes[:, None])[:, None, :, None, None]
        real = (angles.cos() * valid_rows).sum(2) / sizes[:, None, None, None]
        imaginary = (angles.sin() * valid_rows).sum(2) / sizes[:, None, None, None]
        signatures = torch.stack((real, imaginary), -1).permute(0, 2, 1, 3, 4)
        signatures = signatures.reshape(len(batch), n, local_dim).float()

        for i, (idx_list, t_list) in enumerate(zip(indices, times)):
            local_features.append(signatures[i, idx_list].cpu())
            norm_times.append(torch.tensor(t_list, dtype=torch.float32))

        done = min(start + batch_size, len(cascades))
        if done % 10000 < batch_size or done == len(cascades):
            print(f"  [CasFT GraphWave] embedded {done:,}/{len(cascades):,}", flush=True)

    return local_features, norm_times
