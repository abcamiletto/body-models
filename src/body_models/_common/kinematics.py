"""Shared skeleton utilities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from jaxtyping import Float, Int
from nanomanifold import SO3

from body_models._common import ops
from body_models._rotations import RotationType, rotation_ndim

Array = Any

Front = tuple[tuple[int, ...], tuple[int, ...]]
_TREE_CACHE: dict[tuple[int, ...], KinematicTree] = {}
_ANCESTRY_CACHE: dict[tuple[int, ...], Float[np.ndarray, "J J"]] = {}
_SLICED_ANCESTRY_CACHE: dict[
    tuple[tuple[int, ...], tuple[int, ...] | None, tuple[int, ...] | None],
    Float[np.ndarray, "L P"],
] = {}


@dataclass(frozen=True)
class KinematicTree:
    """Immutable parent tree and its depth-parallel traversal."""

    parents: tuple[int, ...]
    fronts: tuple[Front, ...]

    @property
    def roots(self) -> tuple[int, ...]:
        """Root joint indices."""
        return self.fronts[0][0] if self.fronts else ()

    @classmethod
    def from_parents(cls, parents: Int[np.ndarray, "J"] | Sequence[int]) -> KinematicTree:
        parent_tuple = tuple(int(parent) for parent in parents)
        return cls(parent_tuple, tuple(_compute_kinematic_fronts(parent_tuple)))

    def ancestry_matrix(
        self,
        *,
        link_indices: Sequence[int] | None = None,
        pose_indices: Sequence[int] | None = None,
    ) -> Float[np.ndarray, "L P"]:
        """Return a ``[J_links, J_pose]`` 0/1 ancestry matrix.

        Entry ``[l, p]`` is ``1`` iff ``pose_indices[p]`` is an ancestor of
        ``link_indices[l]`` (including the joint itself).
        """
        num_joints = len(self.parents)
        if link_indices is not None:
            links = tuple(int(joint) for joint in link_indices)
            if any(joint < 0 or joint >= num_joints for joint in links):
                raise IndexError(f"joint_indices must be in [0, {num_joints})")
        else:
            links = None

        if pose_indices is not None:
            poses = tuple(int(joint) for joint in pose_indices)
            if any(joint < 0 or joint >= num_joints for joint in poses):
                raise IndexError(f"pose_indices must be in [0, {num_joints})")
        else:
            poses = None

        return _sliced_ancestry(self.parents, links, poses)

    def select(self, joint_indices: Sequence[int]) -> JointSelection:
        """Cover ``joint_indices`` and their ancestor chains on a reindexed tree."""
        selected = tuple(int(joint) for joint in joint_indices)
        num_joints = len(self.parents)
        if any(joint < 0 or joint >= num_joints for joint in selected):
            raise IndexError(f"joint_indices must be in [0, {num_joints})")

        required: set[int] = set()
        pending = list(selected)
        while pending:
            joint = pending.pop()
            if joint in required:
                continue
            required.add(joint)
            parent = self.parents[joint]
            if parent >= 0 and parent != joint:
                pending.append(parent)

        joints = tuple(sorted(required))
        positions = {joint: position for position, joint in enumerate(joints)}
        cover_parents = tuple(
            -1 if (parent := self.parents[joint]) < 0 or parent == joint else positions[parent] for joint in joints
        )
        tree = KinematicTree.from_parents(cover_parents)
        output_indices = tuple(positions[joint] for joint in selected)
        return JointSelection(tree, joints, output_indices)


@dataclass(frozen=True)
class JointSelection:
    """Ancestor-closed joint cover with a reindexed kinematic tree.

    ``cover_indices`` lists the original indices of the selected joints and every
    ancestor. ``output_indices`` gathers the requested joints from the cover.
    """

    tree: KinematicTree
    cover_indices: tuple[int, ...]
    output_indices: tuple[int, ...]


def affine_transforms(
    linear: Float[Array, "*batch 3 3"],
    translation: Float[Array, "*batch 3"] | None = None,
    *,
    xp: Any,
) -> Float[Array, "*batch 4 4"]:
    """Assemble homogeneous transforms from linear maps and translations."""
    if translation is None:
        translation = ops.zeros_as(linear, shape=(*linear.shape[:-2], 3), xp=xp)

    batch_shape = xp.broadcast_shapes(linear.shape[:-2], translation.shape[:-1])
    linear = xp.broadcast_to(linear, (*batch_shape, 3, 3))
    translation = xp.broadcast_to(translation, (*batch_shape, 3))
    upper = xp.concat([linear, translation[..., None]], axis=-1)
    bottom = ops.zeros_as(upper, shape=(*batch_shape, 1, 4), xp=xp)
    bottom = ops.at_set(bottom, (..., 0, 3), 1.0, xp=xp)
    return xp.concat([upper, bottom], axis=-2)


def invert_rigid_transforms(
    transforms: Float[Array, "*batch 4 4"],
    *,
    xp: Any,
) -> Float[Array, "*batch 4 4"]:
    """Invert homogeneous transforms whose linear part is a rotation."""
    rotations = transforms[..., :3, :3]
    translations = transforms[..., :3, 3]
    inverse_rotations = rotations.mT
    inverse_translations = -xp.squeeze(inverse_rotations @ translations[..., None], axis=-1)
    return affine_transforms(inverse_rotations, inverse_translations, xp=xp)


def rotation_between_vectors(
    source: Float[Array, "*batch 3"],
    target: Float[Array, "*batch 3"],
    *,
    xp: Any,
) -> Float[Array, "*batch 3 3"]:
    """Shortest rotation taking ``source`` to ``target``, so that ``R @ source ~ target``.

    Inputs need not be normalized. Antiparallel inputs give a half turn about an
    arbitrary perpendicular axis rather than the degenerate identity.
    """
    source_unit = _normalize(source, xp=xp)
    target_unit = _normalize(target, xp=xp)

    cross = xp.linalg.cross(source_unit, target_unit)
    cross_norm = xp.linalg.vector_norm(cross, axis=-1, keepdims=True)
    dot = xp.clip(xp.sum(source_unit * target_unit, axis=-1, keepdims=True), -1.0, 1.0)

    # The cross product vanishes at the antiparallel pole, so pick any perpendicular axis.
    basis = ops.eye_as(source, batch_dims=source.shape[:-1], xp=xp)
    helper = xp.where(xp.abs(source_unit[..., 0:1]) > 0.6, basis[..., 1, :], basis[..., 0, :])
    antiparallel = dot < -1.0 + 1e-6

    axis = _normalize(xp.where(antiparallel, xp.linalg.cross(source_unit, helper), cross), xp=xp)
    angle = xp.where(
        antiparallel[..., 0],
        xp.asarray(np.pi, dtype=source.dtype),
        xp.atan2(cross_norm[..., 0], dot[..., 0]),
    )
    return SO3.convert(angle[..., None] * axis, src="axis_angle", dst="rotmat", xp=xp)


def _normalize(vectors: Float[Array, "*batch 3"], *, xp: Any) -> Float[Array, "*batch 3"]:
    """Scale vectors to unit length, leaving near-zero vectors untouched."""
    norm = xp.linalg.vector_norm(vectors, axis=-1, keepdims=True)
    return vectors / xp.where(norm > 1e-8, norm, xp.ones_like(norm))


def local_joint_offsets(
    joints: Float[Array, "*batch J 3"],
    parents: Sequence[int],
    *,
    xp: Any,
) -> Float[Array, "*batch J 3"]:
    """Convert world-space rest joints to parent-relative translations."""
    if len(parents) != joints.shape[-2]:
        raise ValueError("parents must contain one entry per joint")

    roots = [joint for joint, parent in enumerate(parents) if parent < 0 or parent == joint]
    parent_indices = [joint if joint in roots else int(parent) for joint, parent in enumerate(parents)]
    offsets = joints - joints[..., parent_indices, :]
    if roots:
        offsets = ops.at_set(offsets, (..., roots, slice(None)), joints[..., roots, :], xp=xp)
    return offsets


def compose_kinematic_fronts(
    local_transforms: Float[Array, "*batch J 4 4"],
    fronts: Sequence[Front],
    *,
    xp: Any,
) -> Float[Array, "*batch J 4 4"]:
    """Compose local transforms into world-space transforms."""
    num_joints = local_transforms.shape[-3]
    if num_joints == 0:
        return local_transforms

    world_transforms: list[Float[Array, "*batch 4 4"] | None] = [None] * num_joints
    for joints, parents in fronts:
        if parents[0] < 0:
            for joint in joints:
                world_transforms[joint] = local_transforms[..., joint, :, :]
            continue

        parent_transforms = xp.stack([world_transforms[parent] for parent in parents], axis=-3)
        front_transforms = parent_transforms @ local_transforms[..., joints, :, :]
        for index, joint in enumerate(joints):
            world_transforms[joint] = front_transforms[..., index, :, :]

    return xp.stack(world_transforms, axis=-3)


def _compute_kinematic_fronts(parents: Int[np.ndarray, "J"] | Sequence[int]) -> list[Front]:
    """Group joints by depth for parallel forward kinematics.

    Roots are joints with ``parent < 0`` or ``parent == joint``; they are
    reported with parent ``-1``. Raises on cyclic parent chains.
    """
    parents_list = [int(p) for p in parents]
    processed: set[int] = set()
    fronts: list[Front] = []
    while len(processed) < len(parents_list):
        joints: list[int] = []
        joint_parents: list[int] = []
        for j, parent in enumerate(parents_list):
            if j in processed:
                continue
            if parent < 0 or parent == j or parent in processed:
                joints.append(j)
                joint_parents.append(-1 if parent < 0 or parent == j else parent)
        if not joints:
            raise ValueError(f"Invalid parent chain: {parents_list}")
        fronts.append((tuple(joints), tuple(joint_parents)))
        processed.update(joints)
    return fronts


def cached_kinematic_tree(parents: tuple[int, ...]) -> KinematicTree:
    """Return a cached :class:`KinematicTree` for an immutable parent tuple."""
    tree = _TREE_CACHE.get(parents)
    if tree is None:
        tree = KinematicTree.from_parents(parents)
        _TREE_CACHE[parents] = tree
    return tree


def _ancestry_numpy(parents: tuple[int, ...]) -> Float[np.ndarray, "J J"]:
    """Return a cached ``[J, J]`` 0/1 ancestry matrix."""
    matrix = _ANCESTRY_CACHE.get(parents)
    if matrix is None:
        num_joints = len(parents)
        matrix = np.zeros((num_joints, num_joints), dtype=np.float32)
        for link in range(num_joints):
            current = link
            while True:
                matrix[link, current] = 1.0
                parent = parents[current]
                if parent < 0 or parent == current:
                    break
                current = parent
        _ANCESTRY_CACHE[parents] = matrix
    return matrix


def _sliced_ancestry(
    parents: tuple[int, ...],
    links: tuple[int, ...] | None,
    poses: tuple[int, ...] | None,
) -> Float[np.ndarray, "L P"]:
    """Return a cached contiguous ``[J_links, J_pose]`` slice of the ancestry matrix."""
    key = (parents, links, poses)
    matrix = _SLICED_ANCESTRY_CACHE.get(key)
    if matrix is None:
        matrix = _ancestry_numpy(parents)
        if links is not None:
            matrix = matrix[list(links), :]
        if poses is not None:
            matrix = matrix[:, list(poses)]
        matrix = np.ascontiguousarray(matrix)
        _SLICED_ANCESTRY_CACHE[key] = matrix
    return matrix


def ancestry_array(
    runtime: Any,
    tree: KinematicTree,
    *,
    like: Float[Array, "..."],
    link_indices: Sequence[int] | None = None,
    pose_indices: Sequence[int] | None = None,
) -> Float[Array, "L P"]:
    """Materialize a ``[J_links, J_pose]`` float ancestry matrix matching ``like``."""
    matrix = tree.ancestry_matrix(link_indices=link_indices, pose_indices=pose_indices)
    if matrix.shape[0] == 0:
        return runtime.zeros(matrix.shape, like=like)
    return runtime.asarray(matrix, like=like)


def rotational_spatial_twists(
    parent_rotations: Float[Array, "*batch J_pose 3 3"],
    joint_origins: Float[Array, "*batch J_pose 3"],
    axis_angles: Float[Array, "*batch J_pose 3"],
    ancestry: Float[Array, "J_links J_pose"],
    *,
    xp: Any,
) -> Float[Array, "*batch J_pose 3 J_links 6"]:
    """Compute world-frame spatial twists ``(v, omega)`` for rotational joints.

    Each posed joint ``j`` rotates about ``joint_origins[..., j, :]`` via
    ``R_pre_j @ exp([axis_angles[..., j, :]]_x)``, where ``R_pre_j`` is
    ``parent_rotations[..., j, :, :]``. For each axis-angle component ``c`` and
    link ``l``, the returned twist ``(v, w)`` moves any point ``x`` on link
    ``l`` at velocity ``v + cross(w, x)``.
    """
    left_jacobian = SO3.left_jacobian(axis_angles, xp=xp)
    omega = (parent_rotations @ left_jacobian).mT
    origins = xp.broadcast_to(joint_origins[..., None, :], omega.shape)
    linear = xp.linalg.cross(origins, omega)
    joint_twists = xp.concat([linear, omega], axis=-1)
    return xp.einsum("lj,...jck->...jclk", ancestry, joint_twists)


def rotational_twists_from_skeleton(
    runtime: Any,
    tree: KinematicTree,
    skeleton: Float[Array, "*batch J 4 4"],
    parent_rotations: Float[Array, "*batch J_pose 3 3"],
    pose: Float[Array, "*batch J N"] | Float[Array, "*batch J 3 3"],
    rotation_type: RotationType,
    *,
    joint_indices: Sequence[int] | None = None,
) -> Float[Array, "*batch J_pose 3 L 6"]:
    """Compute spatial twists for non-root joints given posed world transforms and pre-rotation frames."""
    xp = runtime.xp
    pose_articulated = pose[..., 1:, :, :] if rotation_ndim(rotation_type) > 1 else pose[..., 1:, :]
    axis_angles = (
        pose_articulated
        if rotation_type == "axis_angle"
        else SO3.convert(pose_articulated, src=rotation_type, dst="axis_angle", xp=xp)
    )
    world_batch = skeleton.shape[:-3]
    axis_angles = xp.broadcast_to(axis_angles, (*world_batch, *axis_angles.shape[-2:]))
    ancestry = ancestry_array(
        runtime,
        tree,
        like=axis_angles,
        link_indices=joint_indices,
        pose_indices=range(1, len(tree.parents)),
    )
    return rotational_spatial_twists(
        parent_rotations,
        skeleton[..., 1:, :3, 3],
        axis_angles,
        ancestry,
        xp=xp,
    )


def compute_sparse_skin_weights(
    weights: Float[np.ndarray, "V J"],
    threshold: float = 1e-8,
) -> tuple[Int[np.ndarray, "V K"], Float[np.ndarray, "V K"]]:
    """Compact dense per-vertex joint weights into (indices, weights) slots.

    K is the max active joints of any vertex; unused slots have index -1 and
    weight 0.
    """
    counts = (np.abs(weights) > threshold).sum(axis=1)
    indices = np.full((weights.shape[0], int(counts.max(initial=0))), -1, dtype=np.int32)
    values = np.zeros(indices.shape, dtype=weights.dtype)
    for vertex, row in enumerate(weights):
        active = np.flatnonzero(np.abs(row) > threshold)
        indices[vertex, : len(active)] = active
        values[vertex, : len(active)] = row[active]
    return indices, values
