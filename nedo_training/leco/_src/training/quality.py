"""Screen generated v3 episodes at full contact stiffness and flag collapsed objects."""

import math

import torch


class UnsafeStart(ValueError):
    """Retry this draw before it reaches the optimizer."""


def determinant(edges):
    return (edges[..., 0, :] * torch.linalg.cross(edges[..., 1, :], edges[..., 2, :])).sum(-1)


@torch.no_grad()
def screen_start(episode):
    """Check current contacts, independent of the contact curriculum and the pose guess."""
    solver, x = episode.solver, episode.state.positions
    model = solver.model
    meta = episode.sequence.metadata
    contact = solver.body_query.query(x, episode.control.body_current)
    pairs = solver.detect(x).contacts
    values, _ = solver.energy._evaluate(x, x, x, contact, cloth_pairs=pairs, compute_gradients=False)
    terms = dict(zip(solver.energy.term_names, values.unbind(), strict=False))
    # Express the stored energy as an equivalent fall height, also for zero-g load probes.
    force = model.vertex_mass.double().sum() * (model.config.gravity or 9.81)
    membrane = terms["stretching"].double().abs()
    bend = terms["bending"]
    collision = terms["body_contact"] + terms["cloth_contact"]
    tet = x.new_zeros(())
    if model.tets is not None:
        # The FP32 constitutive expression can suffer cancellation near F = I.
        a, b = model.rest[model.tets].double(), x[model.tets].double()
        rest = a[:, 1:] - a[:, :1]
        deformed = b[:, 1:] - b[:, :1]
        volume = determinant(rest) / 6
        F = torch.linalg.solve_ex(rest, deformed).result
        delta = determinant(F) - 1
        mu, lam, _ = model.tet_materials.double().T
        tet = (
            (volume * (0.5 * mu * (F.square().sum((1, 2)) - 3) - mu * delta + 0.5 * (lam + mu) * delta.square()))
            .sum()
            .abs()
        )
    ratios = model.edge_ratios(x)
    metrics = torch.stack(
        [
            membrane / force,
            bend / force,
            collision / force,
            tet / force,
            contact.clearance.min(),
            ratios.min(),
            ratios.max(),
        ]
    ).tolist()
    if not all(map(math.isfinite, metrics)):
        raise UnsafeStart("nonfinite")
    stretch, bending, contacts, solid, gap, minimum, maximum = metrics
    height = stretch + bending + contacts + solid
    if gap < -1e-5 or contacts > 0.05:
        raise UnsafeStart("contact")
    if minimum < 0.5 or maximum > 2:
        raise UnsafeStart("edge")
    if height > (0.9 if meta.get("intentional_preload") else 0.25):
        raise UnsafeStart("stored_energy")
    meta["start_quality"] = {
        "height_m": height,
        "membrane_m": stretch,
        "bending_m": bending,
        "contact_m": contacts,
        "tet_m": solid,
        "gap_m": gap,
        "min_ratio": minimum,
        "max_ratio": maximum,
    }

    if episode.sequence.source == "soma_v3":
        # Probe how much the moving controls alone would load the stationary cloth.
        target = solver.constrain(x, episode.control)
        next_contact = solver.body_query.query(target, episode.control.body_next)
        next_values, _ = solver.energy._evaluate(
            target, target, target, next_contact, cloth_pairs=solver.detect(target).contacts, compute_gradients=False
        )
        terms = dict(zip(solver.energy.term_names, next_values.unbind(), strict=False))
        stored = terms["stretching"].abs() + terms["bending"] + terms["body_contact"] + terms["cloth_contact"]
        h1, gap1, ratio1 = torch.stack(
            [stored / force, next_contact.clearance.min(), model.edge_ratios(target).max()]
        ).tolist()
        if not (0 <= h1 <= 0.3 and gap1 >= 0 and ratio1 <= 2):
            raise UnsafeStart("onset")
        meta["start_quality"].update(onset_m=h1, onset_gap_m=gap1, onset_max_ratio=ratio1)


def collapsed(model, sequence, x):
    """One boolean per batch member. Never let a large object hide a smaller collapsed one."""
    failed = ~torch.isfinite(x).all(dim=(1, 2))
    if len(sequence.faces):
        tri = x[:, model.faces[: len(sequence.faces)]]
        a, b, c = tri.unbind(2)
        area = 0.5 * torch.linalg.cross(b - a, c - a).norm(dim=-1)
        offset = 0
        pieces = sequence.metadata.get("pieces") or [{"vertices": len(sequence.rest)}]
        for piece in pieces:
            end = offset + piece["vertices"]
            ids = model.faces[: len(sequence.faces), 0]
            ref = model.face_area[: len(sequence.faces)] * ((ids >= offset) & (ids < end))
            failed |= (ref * (area < 0.5 * ref)).sum(-1) > 0.2 * ref.sum()
            offset = end
    offset = 0
    for solid in sequence.metadata.get("solids", []):
        end = offset + solid["tets"]
        ids = model.tets[offset:end]
        rest, moved = model.rest[ids], x[:, ids]
        volume = determinant(rest[:, 1:] - rest[:, :1])
        current = determinant(moved[:, :, 1:] - moved[:, :, :1])
        failed |= current.sum(-1) < 0.7 * volume.sum()
        failed |= ((current <= 0) * volume).sum(-1) > 0.01 * volume.sum()
        offset = end
    return failed
