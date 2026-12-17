"""MANO model implementation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from jaxtyping import Float
from nanomanifold import SO3

from body_models import _config as config
from body_models import _pose_layout as pose_layout
from body_models._base import LinearIdentity, ParameterSpec, PointRegressor, SkinningPose
from body_models._common.deformation import LinearSkeletonIdentity
from body_models._common.kinematics import JointSelection
from body_models._constants import Joint
from body_models._linear_blendshape import LinearBlendshapeModel, PoseBlock
from body_models._rotations import VALID_ROTATION_TYPES, RotationType
from body_models._runtime import ArrayRuntime
from body_models.mano._constants import LEFT_MANO_JOINTS, MANO_HAND_PRESETS, RIGHT_MANO_JOINTS
from body_models.mano._io import load_model_data

Array = Any
HandPreset = Literal["default", "flat", "rest"]


@dataclass(frozen=True)
class ManoConfig:
    """Static MANO behavior preserved outside array state."""

    side: Literal["right", "left"]
    rotation_type: RotationType


class MANO(LinearBlendshapeModel):
    """Skinned hand model with shape and finger-pose controls."""

    has_hands = True
    NUM_JOINTS = 16
    NUM_HAND_CONTROLS = 15
    NUM_SHAPE_COEFFS = 10
    _POSE_LAYOUT = pose_layout.PoseLayout.per_joint(("wrist_rotation", 1), ("hand_pose", NUM_HAND_CONTROLS))

    def __init__(
        self,
        *,
        model_path: Path | str | None = None,
        side: Literal["right", "left"] | None = None,
        flat_hand_mean: bool = False,
        flip_shapedirs: bool = False,
        rotation_type: RotationType = "axis_angle",
        simplify: float = 1.0,
        runtime: ArrayRuntime,
    ) -> None:
        if side is not None and side not in ("right", "left"):
            raise ValueError(f"Invalid side: {side!r}")
        if rotation_type not in VALID_ROTATION_TYPES:
            raise ValueError(f"Invalid rotation_type: {rotation_type!r}")
        if simplify < 1.0:
            raise ValueError("simplify must be >= 1.0")
        if flip_shapedirs and side != "left":
            raise ValueError("flip_shapedirs requires side='left'")

        if (model_path is None) == (side is None):
            raise ValueError("Pass exactly one of model_path or side.")
        resolved_path = config.resolve_model_path("mano", model_path, side)
        assets = load_model_data(
            resolved_path,
            flat_hand_mean=flat_hand_mean,
            flip_shapedirs=flip_shapedirs,
            simplify=simplify,
        )
        self._attach_runtime(runtime)
        self._config = ManoConfig(side=side or "right", rotation_type=rotation_type)
        self._assets = runtime._materialize(assets)

    @property
    def side(self) -> Literal["right", "left"]:
        return self._config.side

    @property
    def rotation_type(self) -> RotationType:
        return self._config.rotation_type

    @property
    def parameter_spec(self) -> dict[str, ParameterSpec]:
        rotation = self.rotation_type
        return {
            "shape": ParameterSpec((self.NUM_SHAPE_COEFFS,), "identity"),
            "hand_pose": ParameterSpec.rotation(rotation, count=self.NUM_HAND_CONTROLS),
            "wrist_rotation": ParameterSpec.rotation(rotation),
            "global_rotation": ParameterSpec.rotation(rotation, role="transform"),
            "global_translation": ParameterSpec((3,), "transform"),
        }

    @property
    def joint_names(self) -> list[str]:
        return list(self._assets.joint_names)

    @property
    def common_joints(self) -> Mapping[Joint, str]:
        joints = LEFT_MANO_JOINTS if self.side == "left" else RIGHT_MANO_JOINTS
        return joints

    def forward_vertices(
        self,
        hand_pose: Float[Array, "*batch 15 N"] | Float[Array, "*batch 15 3 3"],
        *,
        wrist_rotation: Float[Array, "*batch N"] | Float[Array, "*batch 3 3"] | None = None,
        shape: Float[Array, "*batch 10"] | None = None,
        identity: LinearIdentity | None = None,
        global_rotation: Float[Array, "*batch N"] | Float[Array, "*batch 3 3"] | None = None,
        global_translation: Float[Array, "*batch 3"] | None = None,
        vertex_indices: Sequence[int] | None = None,
    ) -> Float[Array, "*batch V 3"]:
        """Compute posed mesh vertices."""
        identity = self._identity_from(identity, self.prepare_identity, shape=shape)
        pose = self.prepare_pose(hand_pose, wrist_rotation=wrist_rotation, identity=identity)
        return self._deform_vertices(identity, pose, global_rotation, global_translation, vertex_indices)

    def forward_skeleton(
        self,
        hand_pose: Float[Array, "*batch 15 N"] | Float[Array, "*batch 15 3 3"],
        *,
        wrist_rotation: Float[Array, "*batch N"] | Float[Array, "*batch 3 3"] | None = None,
        shape: Float[Array, "*batch 10"] | None = None,
        identity: LinearSkeletonIdentity | None = None,
        global_rotation: Float[Array, "*batch N"] | Float[Array, "*batch 3 3"] | None = None,
        global_translation: Float[Array, "*batch 3"] | None = None,
        joint_indices: Sequence[int] | None = None,
    ) -> Float[Array, "*batch 16 4 4"]:
        """Compute posed joint transforms."""
        identity = self._identity_from(identity, self._prepare_skeleton_identity, shape=shape)
        selection = self._joint_selection(joint_indices)
        pose_matrices = self._pose_matrices(hand_pose, wrist_rotation, selection)
        skeleton = self._posed_joints(pose_matrices, identity, selection)
        return self._transform_skeleton(skeleton, global_rotation, global_translation)

    def forward_twists(
        self,
        hand_pose: Float[Array, "*batch 15 N"] | Float[Array, "*batch 15 3 3"],
        *,
        wrist_rotation: Float[Array, "*batch N"] | Float[Array, "*batch 3 3"] | None = None,
        shape: Float[Array, "*batch 10"] | None = None,
        identity: LinearSkeletonIdentity | None = None,
        global_rotation: Float[Array, "*batch N"] | Float[Array, "*batch 3 3"] | None = None,
        global_translation: Float[Array, "*batch 3"] | None = None,
        joint_indices: Sequence[int] | None = None,
    ) -> Float[Array, "*batch 15 3 J 6"]:
        """Compute link spatial twists per unit rate of each posed joint's axis-angle components."""
        identity = self._identity_from(identity, self._prepare_skeleton_identity, shape=shape)
        blocks = [PoseBlock(hand_pose, self.rotation_type, axis_angle_mean=self._assets.hand_mean)]
        return self._forward_twists(
            blocks, wrist_rotation, identity, global_rotation, global_translation, joint_indices
        )

    def forward_points(
        self,
        hand_pose: Float[Array, "*batch 15 N"] | Float[Array, "*batch 15 3 3"],
        *,
        point_regressor: PointRegressor,
        wrist_rotation: Float[Array, "*batch N"] | Float[Array, "*batch 3 3"] | None = None,
        shape: Float[Array, "*batch 10"] | None = None,
        identity: LinearSkeletonIdentity | None = None,
        global_rotation: Float[Array, "*batch N"] | Float[Array, "*batch 3 3"] | None = None,
        global_translation: Float[Array, "*batch 3"] | None = None,
    ) -> Float[Array, "*batch K 3"]:
        """Compute positions defined by a prepared vertex mapping."""
        identity = self._identity_from(identity, self._prepare_skeleton_identity, shape=shape)
        pose = self.prepare_pose(hand_pose, wrist_rotation=wrist_rotation, identity=identity)
        return self._deform_linear_points(point_regressor, identity, pose, global_rotation, global_translation)

    def prepare_identity(
        self,
        shape: Float[Array, "*batch 10"],
    ) -> LinearIdentity:
        """Precompute identity-dependent state for repeated forward passes."""
        return self._prepare_linear_identity(shape)

    def prepare_pose(
        self,
        hand_pose: Float[Array, "*batch 15 N"] | Float[Array, "*batch 15 3 3"],
        *,
        wrist_rotation: Float[Array, "*batch N"] | Float[Array, "*batch 3 3"] | None = None,
        identity: LinearSkeletonIdentity,
    ) -> SkinningPose:
        """Precompute pose-dependent state for repeated forward passes."""
        pose_matrices = self._pose_matrices(hand_pose, wrist_rotation)
        return self._prepare_linear_pose(pose_matrices, identity)

    def _pose_matrices(
        self,
        hand_pose: Float[Array, "*batch 15 N"] | Float[Array, "*batch 15 3 3"],
        wrist_rotation: Float[Array, "*batch N"] | Float[Array, "*batch 3 3"] | None,
        selection: JointSelection | None = None,
    ) -> Float[Array, "*batch 16 3 3"]:
        blocks = [
            PoseBlock(hand_pose, self.rotation_type, axis_angle_mean=self._assets.hand_mean),
        ]
        return self._assemble_pose_matrices(blocks, wrist_rotation, selection)

    def get_rest_pose(
        self,
        *,
        batch_dims: tuple[int, ...] = (),
        dtype: Any | None = None,
        hands: HandPreset = "default",
    ) -> dict[str, Float[Array, "..."]]:
        """Return zero shape controls and identity rotations."""
        if hands not in ("default", "flat", "rest"):
            raise ValueError(f"Invalid hands: {hands!r}")

        params = super().get_rest_pose(batch_dims=batch_dims, dtype=dtype)
        if hands != "default":
            params["hand_pose"] = self._hand_preset(batch_dims, params["hand_pose"], hands)
        return params

    def _hand_preset(
        self,
        batch_dims: tuple[int, ...],
        like: Float[Array, "..."],
        hands: HandPreset,
    ) -> Float[Array, "*batch 15 N"]:
        axis_angle = self._runtime.asarray(MANO_HAND_PRESETS[self.side][hands], like=like).reshape(
            self.NUM_HAND_CONTROLS,
            3,
        )
        axis_angle = self._runtime.xp.broadcast_to(axis_angle, (*batch_dims, *axis_angle.shape))
        return SO3.convert(axis_angle, src="axis_angle", dst=self.rotation_type, xp=self._runtime.xp)


__all__ = ["MANO", "ManoConfig"]
