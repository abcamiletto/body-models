"""Tests for spatial twists (forward_twists)."""

from __future__ import annotations

import model_cases
import numpy as np
import pytest
from nanomanifold import SO3

from body_models._common import kinematics
from body_models._common.kinematics import KinematicTree
from body_models.skel import _pose as skel_pose

ROTATIONAL_MODELS = [case for case in model_cases.MODELS if case[0] not in ("mhr", "skel")]
RIGID_MODELS = [case for case in model_cases.MODELS if case[0] != "mhr"]


def _random_params(
    model, name: str, *, batch_dims: tuple[int, ...] = (), dtype=np.float64, seed: int = 42, scale: float = 0.5
):
    rng = np.random.default_rng(seed)
    params = model.get_rest_pose(batch_dims=batch_dims, dtype=dtype)
    for key, value in params.items():
        spec = model.parameter_spec[key]
        if spec.role == "identity":
            if name == "anny":
                params[key] = rng.uniform(0.1, 0.9, size=value.shape).astype(dtype)
            else:
                params[key] = rng.normal(0.0, 0.5, size=value.shape).astype(dtype)
        else:
            params[key] = rng.normal(0.0, scale, size=value.shape).astype(dtype)
    return params


def _assert_rotational_twists_match_fd(
    model, params, *, eps: float = 1e-6, atol: float = 1e-5, max_joints_per_group: int | None = None
) -> None:
    twists = np.asarray(model.forward_twists(**params))
    skeleton = np.asarray(model.forward_skeleton(**params))
    rotations = skeleton[..., :3, :3]
    origins = skeleton[..., :3, 3]

    for param_name, joint_indices in model.pose_joint_indices.items():
        if model.parameter_spec[param_name].dims == (3,):
            continue
        if max_joints_per_group is None or len(joint_indices) <= max_joints_per_group:
            sample_positions = range(len(joint_indices))
        else:
            step = max(1, len(joint_indices) // max_joints_per_group)
            sample_positions = range(0, len(joint_indices), step)

        for pos in sample_positions:
            pose_index = joint_indices[pos] - 1
            for comp in range(3):
                plus_params = dict(params)
                minus_params = dict(params)
                arr_plus = params[param_name].copy()
                arr_minus = params[param_name].copy()
                arr_plus[..., pos, comp] += eps
                arr_minus[..., pos, comp] -= eps
                plus_params[param_name] = arr_plus
                minus_params[param_name] = arr_minus

                t_plus = np.asarray(model.forward_skeleton(**plus_params))
                t_minus = np.asarray(model.forward_skeleton(**minus_params))
                do_fd = (t_plus[..., :3, 3] - t_minus[..., :3, 3]) / (2 * eps)
                dR_fd = (t_plus[..., :3, :3] - t_minus[..., :3, :3]) / (2 * eps)
                omega_fd = np.asarray(SO3.vee(dR_fd @ np.swapaxes(rotations, -1, -2), xp=np))

                v = twists[..., pose_index, comp, :, :3]
                omega = twists[..., pose_index, comp, :, 3:]
                do_pred = v + np.cross(omega, origins)

                np.testing.assert_allclose(
                    do_pred,
                    do_fd,
                    atol=atol,
                    rtol=1e-4,
                    err_msg=f"Origin velocity mismatch for {type(model).__name__}.{param_name}[{pos}, {comp}]",
                )
                np.testing.assert_allclose(
                    omega,
                    omega_fd,
                    atol=atol,
                    rtol=1e-4,
                    err_msg=f"Angular velocity mismatch for {type(model).__name__}.{param_name}[{pos}, {comp}]",
                )


@pytest.mark.fast
@pytest.mark.parametrize("backend", ["numpy", "torch", "jax.numpy"])
@pytest.mark.parametrize("batch_shape", [(), (0,), (2, 0), (2, 3)])
def test_rotational_spatial_twists_batch_shapes(backend: str, batch_shape: tuple[int, ...]) -> None:
    xp = pytest.importorskip(backend)
    tree = KinematicTree.from_parents([-1, 0, 1])
    parent_rotations = xp.broadcast_to(xp.eye(3, dtype=xp.float32), (*batch_shape, 2, 3, 3))
    origins = xp.zeros((*batch_shape, 2, 3), dtype=xp.float32)
    axis_angles = xp.zeros((*batch_shape, 2, 3), dtype=xp.float32)
    ancestry = xp.asarray(tree.ancestry_matrix(pose_indices=[1, 2]), dtype=xp.float32)

    twists = kinematics.rotational_spatial_twists(parent_rotations, origins, axis_angles, ancestry, xp=xp)
    assert tuple(twists.shape) == (*batch_shape, 2, 3, 3, 6)


@pytest.mark.fast
def test_kinematic_tree_ancestry_matrix() -> None:
    tree = KinematicTree.from_parents([-1, 0, 1, 0, 3])
    expected = np.array(
        [
            [1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0],
            [1, 0, 0, 1, 0],
            [1, 0, 0, 1, 1],
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(tree.ancestry_matrix(), expected)
    np.testing.assert_array_equal(
        tree.ancestry_matrix(link_indices=[2, 4], pose_indices=[1, 2, 3, 4]),
        np.array([[1, 1, 0, 0], [0, 0, 1, 1]], dtype=np.float32),
    )
    assert tree.ancestry_matrix(link_indices=[], pose_indices=[1, 2]).shape == (0, 2)
    with pytest.raises(IndexError, match="joint_indices"):
        tree.ancestry_matrix(link_indices=[5])
    # Equality and hash remain solely driven by parents/fronts.
    assert tree == KinematicTree(tree.parents, tree.fronts)
    assert hash(tree) == hash(KinematicTree(tree.parents, tree.fronts))


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("flat_hand_mean", [False, True])
@pytest.mark.parametrize("scale", [0.0, 1e-5, 0.6, 2.2])
def test_mano_forward_twists_matches_finite_differences(side: str, flat_hand_mean: bool, scale: float) -> None:
    from body_models.mano.numpy import MANO

    kwargs = {"side": side, "flat_hand_mean": flat_hand_mean}
    if side == "left" and flat_hand_mean:
        kwargs["flip_shapedirs"] = True
    model = MANO(**kwargs)
    params = _random_params(model, "mano", dtype=np.float64, seed=101, scale=scale)
    if scale == 0.0:
        # Keep non-zero shape and global transform even when finger angles are exactly zero.
        rng = np.random.default_rng(102)
        params["shape"] = rng.normal(0.0, 0.5, size=params["shape"].shape)
        params["wrist_rotation"] = rng.normal(0.0, 0.4, size=params["wrist_rotation"].shape)
        params["global_rotation"] = rng.normal(0.0, 0.4, size=params["global_rotation"].shape)
        params["global_translation"] = rng.normal(0.0, 0.4, size=params["global_translation"].shape)

    twists = model.forward_twists(**params)
    assert twists.shape == (15, 3, 16, 6)
    _assert_rotational_twists_match_fd(model, params, atol=1e-7)


@pytest.mark.parametrize("side", ["right", "left"])
def test_mano_anatomical_subspace_einsum_matches_directional_fd(side: str) -> None:
    """Verify the downstream einsum('njc,...jclk->...nlk', axes, twists) workflow."""
    from body_models.mano.numpy import MANO

    model = MANO(side=side)
    rng = np.random.default_rng(7)
    params = _random_params(model, "mano", batch_dims=(2,), dtype=np.float64, seed=7)
    # 21-DOF anatomical subspace axes of shape (21, 15, 3).
    axes = rng.normal(0.0, 1.0, size=(21, 15, 3))
    axes /= np.linalg.norm(axes, axis=-1, keepdims=True) + 1e-8

    twists = model.forward_twists(**params)
    anatomical_twists = np.einsum("njc,...jclk->...nlk", axes, twists)
    assert anatomical_twists.shape == (2, 21, 16, 6)

    skeleton = model.forward_skeleton(**params)
    rotations = skeleton[..., :3, :3]
    origins = skeleton[..., :3, 3]
    eps = 1e-6
    for dof in (0, 7, 14, 20):
        plus = dict(params, hand_pose=params["hand_pose"] + eps * axes[dof])
        minus = dict(params, hand_pose=params["hand_pose"] - eps * axes[dof])
        tp = model.forward_skeleton(**plus)
        tm = model.forward_skeleton(**minus)
        do_fd = (tp[..., :3, 3] - tm[..., :3, 3]) / (2 * eps)
        dR_fd = (tp[..., :3, :3] - tm[..., :3, :3]) / (2 * eps)
        w_fd = np.asarray(SO3.vee(dR_fd @ np.swapaxes(rotations, -1, -2), xp=np))

        v = anatomical_twists[:, dof, :, :3]
        w = anatomical_twists[:, dof, :, 3:]
        np.testing.assert_allclose(v + np.cross(w, origins), do_fd, atol=1e-7, rtol=1e-5)
        np.testing.assert_allclose(w, w_fd, atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize("rotation_type", ["axis_angle", "quat", "sixd", "rotmat", "matrix"])
def test_mano_forward_twists_matches_across_rotation_types(rotation_type: str) -> None:
    from body_models.mano.numpy import MANO

    ref_model = MANO(side="right", rotation_type="axis_angle")
    params_aa = _random_params(ref_model, "mano", batch_dims=(2,), dtype=np.float64, seed=13, scale=0.4)
    expected = ref_model.forward_twists(**params_aa)

    model = MANO(side="right", rotation_type=rotation_type)
    params = dict(params_aa)
    for key in ("hand_pose", "wrist_rotation", "global_rotation"):
        params[key] = SO3.convert(params_aa[key], src="axis_angle", dst=rotation_type, xp=np)
    actual = model.forward_twists(**params)
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(("name", "model_class", "kwargs"), ROTATIONAL_MODELS)
def test_all_rotational_models_forward_twists_match_finite_differences(name: str, model_class, kwargs) -> None:
    model = model_class(**kwargs)
    params = _random_params(model, name, dtype=np.float64, seed=21, scale=0.45)
    twists = model.forward_twists(**params)
    assert twists.shape == (model.num_joints - 1, 3, model.num_joints, 6)
    _assert_rotational_twists_match_fd(model, params, atol=1e-5, max_joints_per_group=8)


def test_skel_forward_twists_matches_finite_differences() -> None:
    from body_models.skel.numpy import SKEL

    model = SKEL(gender="male")
    # Test batched input (2,) to exercise advanced indexing and spine/scapula derivatives.
    params = _random_params(model, "skel", batch_dims=(2,), dtype=np.float64, seed=31, scale=0.35)
    # Also pin near-threshold spine angles (around 0.1 rad) on batch entry 1.
    params["body_pose"][1, 17] = 0.099
    params["body_pose"][1, 18] = 0.101
    params["body_pose"][1, 20] = 0.0
    twists = model.forward_twists(**params)
    assert twists.shape == (2, 46, 24, 6)

    skeleton = model.forward_skeleton(**params)
    rotations = skeleton[..., :3, :3]
    origins = skeleton[..., :3, 3]
    packed = skel_pose.pack_pose(np, params["body_pose"], params["head_pose"])
    eps = 1e-6
    for dof in range(46):
        pp = packed.copy()
        pm = packed.copy()
        pp[..., dof] += eps
        pm[..., dof] -= eps
        bp_p, hp_p = skel_pose.unpack_pose(np, pp)
        bp_m, hp_m = skel_pose.unpack_pose(np, pm)
        tp = model.forward_skeleton(
            bp_p,
            hp_p,
            shape=params["shape"],
            global_rotation=params["global_rotation"],
            global_translation=params["global_translation"],
        )
        tm = model.forward_skeleton(
            bp_m,
            hp_m,
            shape=params["shape"],
            global_rotation=params["global_rotation"],
            global_translation=params["global_translation"],
        )
        do_fd = (tp[..., :3, 3] - tm[..., :3, 3]) / (2 * eps)
        dR_fd = (tp[..., :3, :3] - tm[..., :3, :3]) / (2 * eps)
        w_fd = np.asarray(SO3.vee(dR_fd @ np.swapaxes(rotations, -1, -2), xp=np))
        v = twists[:, dof, :, :3]
        w = twists[:, dof, :, 3:]
        np.testing.assert_allclose(v + np.cross(w, origins), do_fd, atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(w, w_fd, atol=1e-5, rtol=1e-4)

    # Pin SKEL canonical DOF ordering: head_pose sits at packed indices 23..25 (joint 13).
    for local_i, packed_dof in enumerate((23, 24, 25)):
        hp_p = params["head_pose"].copy()
        hp_m = params["head_pose"].copy()
        hp_p[..., local_i] += eps
        hp_m[..., local_i] -= eps
        tp = model.forward_skeleton(
            params["body_pose"],
            hp_p,
            shape=params["shape"],
            global_rotation=params["global_rotation"],
            global_translation=params["global_translation"],
        )
        tm = model.forward_skeleton(
            params["body_pose"],
            hp_m,
            shape=params["shape"],
            global_rotation=params["global_rotation"],
            global_translation=params["global_translation"],
        )
        w_fd = np.asarray(
            SO3.vee(((tp[..., :3, :3] - tm[..., :3, :3]) / (2 * eps)) @ np.swapaxes(rotations, -1, -2), xp=np)
        )
        np.testing.assert_allclose(twists[:, packed_dof, :, 3:], w_fd, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("name", ["anny", "garment_measurements", "soma"])
@pytest.mark.parametrize("rotation_type", ["quat", "rotmat"])
def test_non_linear_rotational_models_match_across_rotation_types(name: str, rotation_type: str) -> None:
    model_class = model_cases.backend_model_class(name, "numpy")
    ref_model = model_class(rotation_type="axis_angle")
    params_aa = _random_params(ref_model, name, batch_dims=(2,), dtype=np.float64, seed=17, scale=0.35)
    expected = ref_model.forward_twists(**params_aa)

    model = model_class(rotation_type=rotation_type)
    params = dict(params_aa)
    for key, spec in ref_model.parameter_spec.items():
        if spec.rotation_type is not None:
            params[key] = SO3.convert(params_aa[key], src="axis_angle", dst=rotation_type, xp=np)
    actual = model.forward_twists(**params)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_mano_forward_twists_broadcasts_pose_and_global_batch_dims() -> None:
    from body_models.mano.numpy import MANO

    model = MANO(side="right")
    rng = np.random.default_rng(77)
    hand_pose = rng.normal(0.0, 0.4, size=(3, 1, 15, 3))
    shape = rng.normal(0.0, 0.5, size=(1, 2, 10))
    global_rotation = rng.normal(0.0, 0.4, size=(2, 3))
    global_translation = rng.normal(0.0, 0.4, size=(2, 3))

    actual = model.forward_twists(
        hand_pose,
        shape=shape,
        global_rotation=global_rotation,
        global_translation=global_translation,
    )
    assert actual.shape == (3, 2, 15, 3, 16, 6)
    for i in range(3):
        for j in range(2):
            expected = model.forward_twists(
                hand_pose[i, 0],
                shape=shape[0, j],
                global_rotation=global_rotation[j],
                global_translation=global_translation[j],
            )
            np.testing.assert_allclose(actual[i, j], expected, atol=1e-12, rtol=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["anny", "soma"])
def test_large_scattered_models_full_joint_fd_sweep(name: str) -> None:
    model = model_cases.backend_model_class(name, "numpy")()
    params = _random_params(model, name, dtype=np.float64, seed=99, scale=0.4)
    _assert_rotational_twists_match_fd(model, params, atol=1e-5, max_joints_per_group=None)


def test_mhr_forward_twists_raises_not_implemented() -> None:
    from body_models.mhr.numpy import MHR

    model = MHR()
    params = model.get_rest_pose()
    with pytest.raises(NotImplementedError, match="non-rigid"):
        model.forward_twists(**params)


@pytest.mark.parametrize(("name", "model_class", "kwargs"), RIGID_MODELS)
def test_forward_twists_joint_indices_and_prepared_identity(name: str, model_class, kwargs) -> None:
    model = model_class(**kwargs)
    params = _random_params(model, name, batch_dims=(2,), dtype=np.float32, seed=55, scale=0.3)
    full = np.asarray(model.forward_twists(**params))

    joint_indices = [model.num_joints - 1, 0, model.num_joints - 1, model.num_joints // 2]
    selected = np.asarray(model.forward_twists(**params, joint_indices=joint_indices))
    np.testing.assert_allclose(selected, full[..., joint_indices, :], atol=1e-6, rtol=1e-6)

    empty = np.asarray(model.forward_twists(**params, joint_indices=[]))
    assert empty.shape == (*full.shape[:-2], 0, 6)

    with pytest.raises(IndexError):
        model.forward_twists(**params, joint_indices=[model.num_joints])

    # Prepared identity with batch size 1 broadcasts across pose batch size 2.
    single_identity_params = {
        key: value[:1] for key, value in params.items() if model.parameter_spec[key].role == "identity"
    }
    identity = model.prepare_identity(**single_identity_params)
    broadcast_params = model_cases.with_prepared_identity(model, params, identity)
    # Match the first batch entry's identity for expected comparison.
    ref_params = dict(params)
    for key in single_identity_params:
        ref_params[key] = np.broadcast_to(params[key][:1], params[key].shape)
    expected = np.asarray(model.forward_twists(**ref_params))
    actual = np.asarray(model.forward_twists(**broadcast_params))
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(("name", "model_class", "kwargs"), RIGID_MODELS)
def test_forward_twists_backends_and_batch_shapes(name: str, model_class, kwargs) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("jax")
    import jax.numpy as jnp

    np_model = model_cases.backend_model_class(name, "numpy")(**kwargs)
    th_model = model_cases.backend_model_class(name, "torch")(**kwargs)
    jx_model = model_cases.backend_model_class(name, "jax")(**kwargs)

    for batch in ((), (2,), (0,), (2, 0), (2, 3)):
        p_np = _random_params(np_model, name, batch_dims=batch, dtype=np.float32, seed=9, scale=0.3)
        p_th = {k: torch.as_tensor(v) for k, v in p_np.items()}
        p_jx = {k: jnp.asarray(v) for k, v in p_np.items()}

        t_np = np_model.forward_twists(**p_np)
        with torch.no_grad():
            t_th = th_model.forward_twists(**p_th)
        t_jx = jx_model.forward_twists(**p_jx)

        assert t_np.shape == tuple(t_th.shape) == tuple(t_jx.shape)
        if t_np.size > 0:
            np.testing.assert_allclose(t_th.numpy(), t_np, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(np.asarray(t_jx), t_np, rtol=1e-4, atol=1e-4)


def test_mano_forward_twists_gradients_compile_and_jit() -> None:
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from body_models.mano.jax import MANO as JaxMANO
    from body_models.mano.torch import MANO as TorchMANO

    # Gradients at exact zero pose and non-zero pose in PyTorch and JAX.
    th_model = TorchMANO(side="right").double()
    jx_model = JaxMANO(side="right")

    for zero_pose in (True, False):
        p_np = _random_params(
            model_cases.backend_model_class("mano", "numpy")(side="right"),
            "mano",
            batch_dims=(),
            dtype=np.float64,
            seed=19,
            scale=0.0 if zero_pose else 0.4,
        )
        p_th = {k: torch.as_tensor(v, dtype=torch.float64) for k, v in p_np.items()}
        p_th["hand_pose"] = p_th["hand_pose"].clone().requires_grad_(True)
        loss_th = (th_model.forward_twists(**p_th) ** 2).sum()
        loss_th.backward()
        assert torch.isfinite(p_th["hand_pose"].grad).all()

        p_jx = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in p_np.items()}
        grad_jx = jax.grad(lambda hp, base=p_jx: jnp.sum(jx_model.forward_twists(**(base | {"hand_pose": hp})) ** 2))(
            p_jx["hand_pose"]
        )
        assert np.isfinite(np.asarray(grad_jx)).all()
        np.testing.assert_allclose(p_th["hand_pose"].grad.numpy(), np.asarray(grad_jx), rtol=1e-4, atol=1e-4)

    # torch.compile and jax.jit match eager values at a non-trivial pose.
    th_f32 = TorchMANO(side="right")
    p_np_b = _random_params(
        model_cases.backend_model_class("mano", "numpy")(side="right"),
        "mano",
        batch_dims=(2,),
        dtype=np.float32,
        seed=29,
        scale=0.5,
    )
    p_th_b = {k: torch.as_tensor(v) for k, v in p_np_b.items()}
    with torch.no_grad():
        eager = th_f32.forward_twists(**p_th_b)
        compiled = torch.compile(th_f32.forward_twists, backend="eager")(**p_th_b)
    assert compiled.shape == (2, 15, 3, 16, 6)
    torch.testing.assert_close(compiled, eager, rtol=1e-5, atol=1e-5)

    p_jx_b = {k: jnp.asarray(v) for k, v in p_np_b.items()}
    eager_jx = jx_model.forward_twists(**p_jx_b)
    jitted = jax.jit(jx_model.forward_twists)(**p_jx_b)
    assert np.asarray(jitted).shape == (2, 15, 3, 16, 6)
    np.testing.assert_allclose(np.asarray(jitted), np.asarray(eager_jx), rtol=1e-5, atol=1e-5)
