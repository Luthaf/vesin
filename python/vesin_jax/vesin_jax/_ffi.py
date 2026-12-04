import jax
import jax.numpy as jnp


def vesin_jax_compute(points, box, options, return_n_pairs):
    """
    Run ``vesin_jax_compute``, returning the pairs, shifts, and number of pairs needed
    by the neighbor list. ``options`` is a tuple of static parameters.

    If ``return_n_pairs`` is ``True``, too many pairs for the outputs is not an error,
    and all the returned pairs are padding instead. The caller should then check the
    number of pairs needed.

    The pairs and number of pairs are ``int64`` if 64-bit arrays are enabled in JAX,
    and ``int32`` otherwise.
    """
    (
        periodic_x,
        periodic_y,
        periodic_z,
        cutoff,
        full,
        sorted,
        padded_to,
        fixed_n_pairs,
        skin,
        algorithm,
        n_threads,
    ) = options

    # exactly one of these must be set
    assert (padded_to > 0) != (fixed_n_pairs > 0)

    if padded_to > 0:
        n_pairs = points.shape[0] * padded_to
    else:
        n_pairs = fixed_n_pairs

    compute = jax.ffi.ffi_call(
        "vesin_jax_compute",
        (
            jax.ShapeDtypeStruct(
                (n_pairs, 2), jax.dtypes.canonicalize_dtype(jnp.int64)
            ),
            jax.ShapeDtypeStruct((n_pairs, 3), jnp.int32),
            jax.ShapeDtypeStruct((), jax.dtypes.canonicalize_dtype(jnp.int64)),
        ),
        has_side_effect=True,
        vmap_method="sequential",
    )

    return compute(
        jax.lax.stop_gradient(points),
        jax.lax.stop_gradient(box),
        jnp.array([periodic_x, periodic_y, periodic_z], dtype=jnp.bool_),
        cutoff=cutoff,
        full=full,
        sorted=sorted,
        padded_to=padded_to,
        fixed_n_pairs=fixed_n_pairs,
        skin=skin,
        algorithm=algorithm,
        n_threads=n_threads,
        return_n_pairs=return_n_pairs,
    )


########################################################################################


def vesin_jax_compute_dynamic(points, box, state, options):
    """
    Run ``vesin_jax_compute_dynamic``, returning the number of pairs to copy as an array
    on the same device as ``points``. ``state`` is the address of the state created by
    ``vesin_jax_create_dynamic_state``, and ``options`` is a tuple of static parameters.
    """
    (
        periodic_x,
        periodic_y,
        periodic_z,
        cutoff,
        full,
        sorted,
        padded_to,
        fixed_n_pairs,
        skin,
        algorithm,
        n_threads,
    ) = options

    assert padded_to == 0
    assert fixed_n_pairs == 0

    compute = jax.ffi.ffi_call(
        "vesin_jax_compute_dynamic",
        jax.ShapeDtypeStruct((1,), jax.dtypes.canonicalize_dtype(jnp.int64)),
        has_side_effect=True,
        vmap_method="sequential",
    )
    return compute(
        jax.lax.stop_gradient(points),
        jax.lax.stop_gradient(box),
        jnp.array([periodic_x, periodic_y, periodic_z], dtype=jnp.bool_),
        state=state,
        cutoff=cutoff,
        full=full,
        sorted=sorted,
        skin=skin,
        algorithm=algorithm,
        n_threads=n_threads,
    )


def vesin_jax_copy_out(state, n_pairs):
    """
    Copy the pairs and shifts computed by ``vesin_jax_compute_dynamic``, given the
    ``n_pairs`` array it returned. Passing this array makes sure the copy runs on the
    same device, after the calculation.
    """
    try:
        n_pairs_int = int(n_pairs[0])
    except jax.errors.ConcretizationTypeError:
        raise RuntimeError(
            "the number of pairs in the neighbor list is only known after the "
            "calculation, which is not compatible with jax.jit, or jax.vmap. "
            "Set `padded_to` to a fixed number of pairs per point, or "
            "`fixed_n_pairs` to a fixed total number of pairs to use these "
            "functions."
        )

    copy_out = jax.ffi.ffi_call(
        "vesin_jax_copy_out",
        (
            jax.ShapeDtypeStruct(
                (n_pairs_int, 2), jax.dtypes.canonicalize_dtype(jnp.int64)
            ),
            jax.ShapeDtypeStruct((n_pairs_int, 3), jnp.int32),
        ),
        has_side_effect=True,
        vmap_method="sequential",
    )
    pairs, shifts = copy_out(n_pairs, state=state)

    return pairs, shifts
