from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Any, ClassVar, Literal

from jaxtyping import Float, Int
from nanomanifold import SO3

from body_models import _pose_layout as pose_layout
from body_models import _state as state
from body_models._common import deformation, point_regression, skinning
from body_models._constants import Joint
from body_models._rotations import RotationType, rotation_dims, rotation_ndim
from body_models._runtime import ArrayRuntime

Array = Any
ParameterRole = Literal["identity", "pose", "transform"]


@dataclass(frozen=True)
class ParameterSpec:
    """Array dims, role, and numeric default of one model parameter."""

    dims: tuple[int, ...]
    role: ParameterRole
    default: float = field(default=0.0, kw_only=True)
    rotation_type: RotationType | None = field(default=None, kw_only=True)

    @classmethod
    def rotation(
        cls,
        rotation_type: RotationType,
        *,
        count: int | None = None,
        role: ParameterRole = "pose",
    ) -> ParameterSpec:
        """Describe one rotation or a vector of rotations."""
        leading_dims = () if count is None else (count,)
        return cls(
            dims=(*leading_dims, *rotation_dims(rotation_type)),
            role=role,
            rotation_type=rotation_type,
        )


CorrectiveBasis = deformation.CorrectiveBasis
DenseCorrectiveBasis = deformation.DenseCorrectiveBasis
LinearIdentity = deformation.LinearIdentity
PointRegressor = point_regression.PointRegressor
SkinningSpec = deformation.SkinningSpec
SkinningIdentity = deformation.SkinningIdentity
SkinningPose = deformation.SkinningPose
SparseCorrectiveBasis = deformation.SparseCorrectiveBasis


def _sided_counterpart(name: str, affix: str, other_affix: str) -> str | None:
    """Joint name with its side affix swapped, or None when the name lacks the affix."""
    if name.startswith(affix):
        return other_affix + name.removeprefix(affix)
    if name.endswith(affix):
        return name.removesuffix(affix) + other_affix
    return None


class SkinnedModel(ABC):
    """Base class for skinned body models."""

    _COMMON_JOINTS: ClassVar[Mapping[Joint, str]] = {}
    _POSE_LAYOUT: ClassVar[pose_layout.PoseLayout | None] = None
    # Left and right joint-name affixes, matched as a prefix or a suffix.
    _SIDE_AFFIXES: ClassVar[tuple[str, str] | None] = None
    _state_fields: ClassVar[tuple[str, ...]] = ("_assets",)
    _config: Any
    _runtime: ArrayRuntime
    has_face: ClassVar[bool] = False
    has_hands: ClassVar[bool] = False

    @property
    def runtime(self) -> ArrayRuntime:
        """Array runtime used by this model."""
        return self._runtime

    def _attach_runtime(self, runtime: ArrayRuntime) -> None:
        self._runtime = runtime
        if runtime.name == "jax":
            _register_jax_model(type(self))

    def __setstate__(self, values: dict[str, Any]) -> None:
        self.__dict__.update(values)
        if self.runtime.name != "jax":
            return
        _register_jax_model(type(self))
        state.register_jax_state(tuple(getattr(self, name) for name in self._state_fields))

    @property
    @abstractmethod
    def faces(self) -> Int[Array, "F C"]:
        """Mesh face indices. Shape [F, 3] for triangles or [F, 4] for quads."""

    @property
    def num_joints(self) -> int:
        """Number of joints in the skeleton."""
        return len(self.parents)

    @property
    @abstractmethod
    def num_vertices(self) -> int:
        """Number of mesh vertices."""

    @property
    @abstractmethod
    def joint_names(self) -> list[str]:
        """Joint names in joint index order."""

    @property
    @abstractmethod
    def parents(self) -> list[int]:
        """Parent indices in joint_names order, with -1 for the root."""

    @property
    def common_joints(self) -> Mapping[Joint, str]:
        """Common anatomical joints mapped to this model's native joint names."""
        return self._COMMON_JOINTS

    @property
    def symmetric_joints(self) -> tuple[tuple[int, int], ...]:
        """
        Left/right joint pairs as ``(left_index, right_index)``, in joint order.

        Indices address the ``J`` axis of :meth:`forward_skeleton` outputs and
        cover the whole native skeleton, including joints outside the
        :class:`Joint` vocabulary. Unpaired joints lie on the midline. Pairs
        describe index correspondence only, not how to mirror a pose.

        Raises:
            ValueError: If a sided joint name has no counterpart.
        """
        if self._SIDE_AFFIXES is None:
            return ()
        left_affix, right_affix = self._SIDE_AFFIXES
        names = self.joint_names
        indices = {name: index for index, name in enumerate(names)}

        pairs = []
        for index, name in enumerate(names):
            right_name = _sided_counterpart(name, left_affix, right_affix)
            counterpart = right_name or _sided_counterpart(name, right_affix, left_affix)
            if counterpart is not None and counterpart not in indices:
                raise ValueError(f"{type(self).__name__} joint {name!r} has no counterpart {counterpart!r}")
            if right_name is not None:
                pairs.append((index, indices[right_name]))
        return tuple(pairs)

    @property
    def pose_joint_indices(self) -> Mapping[str, tuple[int, ...]]:
        """Canonical joints whose local transforms are driven by each pose parameter."""
        layout = self._pose_layout
        if layout is None:
            return {}
        pose_parameters = {name for name, spec in self.parameter_spec.items() if spec.role == "pose"}
        joint_indices = layout.joint_indices
        if set(joint_indices) != pose_parameters:
            raise ValueError("Pose layout does not match pose parameters")
        return joint_indices

    @property
    def _pose_layout(self) -> pose_layout.PoseLayout | None:
        return self._POSE_LAYOUT

    def joint_index(self, joint: Joint) -> int:
        """Resolve a common joint to this model's native joint index."""
        if not isinstance(joint, Joint):
            raise TypeError("joint_index() expects a body_models.Joint; use joint_names.index(...) for native names.")
        try:
            native_name = self.common_joints[joint]
        except KeyError as exc:
            raise KeyError(f"{self.__class__.__name__} has no common joint {joint.value!r}") from exc
        return self.joint_names.index(native_name)

    @property
    @abstractmethod
    def parameter_spec(self) -> Mapping[str, ParameterSpec]:
        """Machine-readable parameters accepted by this model."""

    @abstractmethod
    def forward_skeleton(self, *args, **kwargs) -> Float[Array, "*batch J 4 4"]:
        """
        Compute skeleton joint transforms.

        Signatures vary by model. Outputs use the model's native coordinate
        system and meters.

        Returns:
            World-space transforms with shape ``[*batch, J, 4, 4]`` in meters.
        """

    def forward_twists(self, *args, **kwargs) -> Float[Array, "..."]:
        """
        Compute link spatial twists per unit rate of each pose parameter.

        Signatures match :meth:`forward_skeleton`. Outputs are world-frame
        spatial twists ``(v_x, v_y, v_z, w_x, w_y, w_z)`` such that a point
        ``x`` rigidly attached to link ``l`` moves at velocity
        ``v + cross(w, x)`` per unit parameter rate (meters per radian for
        ``v``, radians per radian for ``w``).

        Rotational models return shape ``[*batch, J - 1, 3, J_links, 6]`` for
        non-root skeleton joints ``1 .. J - 1`` in canonical skeleton order
        (pose parameter ``name`` element ``i`` maps to index
        ``pose_joint_indices[name][i] - 1``). Root rotations (such as
        ``wrist_rotation``, ``pelvis_rotation``, or ``head_rotation``) and
        global transforms affect the posed world-frame twists but are excluded
        from the pose axis. When ``rotation_type`` is not ``"axis_angle"``,
        derivatives are taken with respect to the 3 axis-angle components
        ``log(R)`` of each posed joint's local rotation (plus any pose mean).

        Scalar-DOF rigid models (such as ``SKEL``) return shape
        ``[*batch, D_pose, J_links, 6]`` in canonical packed DOF order.

        Pass ``joint_indices`` to restrict ``J_links`` when only a subset of
        links is needed, as full-skeleton outputs are dense in ``J_pose x J_links``.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support rigid spatial twists")

    def get_rest_pose(
        self,
        *,
        batch_dims: tuple[int, ...] = (),
        dtype: Any | None = None,
    ) -> dict[str, Float[Array, "..."]]:
        """
        Construct canonical parameter defaults from :attr:`parameter_spec`.

        Args:
            batch_dims: Leading batch dimensions.
            dtype: Optional floating-point dtype.

        Returns:
            Complete model parameters at rest.
        """
        return {name: self._parameter_default(spec, batch_dims, dtype) for name, spec in self.parameter_spec.items()}

    def _parameter_default(
        self,
        spec: ParameterSpec,
        batch_dims: tuple[int, ...],
        dtype: Any | None,
    ) -> Float[Array, "..."]:
        runtime = self.runtime
        reference = self._parameter_reference
        if spec.rotation_type is not None:
            encoded_dims = rotation_ndim(spec.rotation_type)
            rotation_batch = spec.dims[:-encoded_dims]
            like = runtime.zeros(batch_dims, like=reference, dtype=dtype)
            return SO3.identity_as(
                like,
                batch_dims=(*batch_dims, *rotation_batch),
                rep=spec.rotation_type,
                xp=runtime.xp,
            )

        value = runtime.zeros((*batch_dims, *spec.dims), like=reference, dtype=dtype)
        return value if spec.default == 0.0 else value + spec.default

    @property
    @abstractmethod
    def skin_weights(self) -> Float[Array, "V J"]:
        """Skinning weights aligned with the public skeleton. Shape [V, J]."""

    @property
    @abstractmethod
    def rest_vertices(self) -> Float[Array, "V 3"]:
        """Mesh vertices in rest pose. Shape [V, 3]."""

    @property
    def _parameter_reference(self) -> Float[Array, "V 3"]:
        return self.rest_vertices

    @property
    def _skinning_triangles(self) -> Int[Array, "F 3"]:
        return self.faces

    @property
    def _skinning_weights(self) -> Float[Array, "V J"]:
        return self.skin_weights

    @property
    def _corrective_basis(self) -> CorrectiveBasis | None:
        return None

    @property
    def skinning_spec(self) -> SkinningSpec:
        """Static topology, render-rig weights, and optional pose correctives."""
        return SkinningSpec(
            triangles=self._skinning_triangles,
            skinning_weights=self._skinning_weights,
            corrective_basis=self._corrective_basis,
        )

    @abstractmethod
    def forward_vertices(self, *args, **kwargs) -> Float[Array, "*batch V 3"]:
        """
        Compute mesh vertices.

        Signatures vary by model. Outputs use the model's native coordinate
        system and meters.

        Returns:
            Mesh vertices with shape ``[*batch, V, 3]`` in meters.
        """

    @abstractmethod
    def forward_points(self, *args, **kwargs) -> Float[Array, "*batch K 3"]:
        """Compute positions defined by a prepared vertex mapping.

        Signatures vary by model. Outputs use the model's native coordinate
        system and meters.
        """

    def apply_pose_correctives(
        self,
        *,
        identity: SkinningIdentity,
        pose: SkinningPose,
    ) -> Float[Array, "*batch V 3"]:
        """Apply prepared pose correctives to identity-dependent rest vertices."""
        vertices = identity["rest_vertices"]
        coefficients = pose.get("pose_coefficients")
        if coefficients is None:
            return vertices
        basis = self._corrective_basis
        if basis is None:
            raise RuntimeError("Prepared pose has corrective coefficients, but the model has no corrective basis.")
        return vertices + basis.apply(coefficients)

    def prepare_point_regressor(
        self,
        mapping: Float[Array, "K V"],
    ) -> PointRegressor:
        """Preproject a vertex mapping for repeated point forwards.

        For Torch, call this after moving the model to its target device.
        """
        if mapping.ndim != 2 or mapping.shape[0] < 1 or mapping.shape[1] != self.num_vertices:
            raise ValueError(
                f"mapping must have shape [K, {self.num_vertices}] with K >= 1, got {tuple(mapping.shape)}"
            )
        mapping = self._runtime.asarray(mapping, like=self.rest_vertices)
        return point_regression.prepare_point_regressor(
            mapping,
            self._skinning_weights,
            self._corrective_basis,
            runtime=self._runtime,
        )

    def _deform_points(
        self,
        point_regressor: PointRegressor,
        identity: SkinningIdentity,
        pose: SkinningPose,
        global_rotation: Float[Array, "*batch N"] | Float[Array, "*batch 3 3"] | None,
        global_translation: Float[Array, "*batch 3"] | None,
    ) -> Float[Array, "*batch K 3"]:
        xp = self._runtime.xp
        rest_points = point_regression.project_rest_points(
            point_regressor,
            identity["rest_vertices"],
            xp=xp,
        )
        points = point_regression.regress_points(point_regressor, rest_points, pose, xp=xp)
        return self._transform_points(points, point_regressor, global_rotation, global_translation)

    def _transform_points(
        self,
        points: Float[Array, "*batch K 3"],
        point_regressor: PointRegressor,
        global_rotation: Float[Array, "*batch N"] | Float[Array, "*batch 3 3"] | None,
        global_translation: Float[Array, "*batch 3"] | None,
    ) -> Float[Array, "*batch K 3"]:
        rotation_type = self.parameter_spec["global_rotation"].rotation_type
        if rotation_type is None:
            raise RuntimeError("global_rotation must declare its rotation type")
        points = skinning.apply_global_transform(
            points,
            global_rotation,
            None,
            rotation_type,
            xp=self._runtime.xp,
        )
        if global_translation is not None:
            points = points + global_translation[..., None, :] * point_regressor["weight_sums"][..., None]
        return points

    @staticmethod
    def _identity_from(identity: Any | None, prepare: Callable[..., Any], /, **raw: Any | None) -> Any:
        """Return the prepared ``identity``, or ``prepare(*raw)`` when none is given; never both."""
        given = [name for name, value in raw.items() if value is not None]
        if identity is not None:
            if given:
                raise ValueError(f"identity cannot be combined with raw identity parameters: {', '.join(given)}")
            return identity
        if len(given) != len(raw):
            verb = "is" if len(raw) == 1 else "are"
            raise ValueError(f"{' and '.join(raw)} {verb} required when identity is not provided")
        return prepare(*raw.values())


_JAX_MODELS: set[type] = set()


def _register_jax_model(model_type: type) -> None:
    if model_type in _JAX_MODELS:
        return
    import jax

    jax.tree_util.register_pytree_node(
        model_type,
        _flatten_model,
        partial(_unflatten_model, model_type),
    )
    _JAX_MODELS.add(model_type)


def _flatten_model(model: SkinnedModel) -> tuple[tuple[Any, ...], tuple[Any, ArrayRuntime]]:
    children = tuple(getattr(model, name) for name in model._state_fields)
    return children, (model._config, model._runtime)


def _unflatten_model(
    model_type: type[SkinnedModel],
    auxiliary: tuple[Any, ArrayRuntime],
    children: tuple[Any, ...],
) -> SkinnedModel:
    config, runtime = auxiliary
    model = model_type.__new__(model_type)
    model._runtime = runtime
    model._config = config
    for name, value in zip(model_type._state_fields, children, strict=True):
        setattr(model, name, value)
    return model
