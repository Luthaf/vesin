import ctypes
from ctypes import POINTER
from typing import List, Optional, Sequence, Union

import numpy as np
import numpy.typing as npt

from ._c_api import (
    VESIN_OUTPUT_TOO_SMALL,
    VESIN_SUCCESS,
    VesinAutoAlgorithm,
    VesinBruteForce,
    VesinCellList,
    VesinCPU,
    VesinCUDA,
    VesinDevice,
    VesinNeighborList,
    VesinOptions,
    VesinUnknownDevice,
)
from ._c_lib import get_library


try:
    import cupy as cp

    HAS_CUPY = True

    CUPY_DTYPES = {
        ctypes.c_size_t: cp.uint64,
        ctypes.c_int32: cp.int32,
        ctypes.c_double: cp.float64,
    }
except ImportError:
    HAS_CUPY = False

try:
    import torch

    HAS_TORCH = True

    TORCH_DTYPES = {
        ctypes.c_size_t: torch.uint64,
        ctypes.c_int32: torch.int32,
        ctypes.c_double: torch.float64,
    }
except ImportError:
    HAS_TORCH = False


def _device_from_array(array):
    """
    Determine the VesinDevice from a numpy or cupy array.

    :param array: numpy array or cupy array
    :return: VesinDevice structure
    """
    if HAS_CUPY and isinstance(array, cp.ndarray):
        return VesinDevice(VesinCUDA, array.device.id)
    elif HAS_TORCH and isinstance(array, torch.Tensor):
        if array.device.type == "cuda":
            return VesinDevice(VesinCUDA, array.device.index or 0)
        else:
            return VesinDevice(VesinCPU, 0)
    else:
        return VesinDevice(VesinCPU, 0)


def _stream_from_array(array):
    """
    Get the stream vesin should use for data in ``array``, i.e. the current
    stream of the corresponding library for this device, or ``None`` on CPU.

    :param array: numpy array, cupy array or torch tensor
    :return: the stream as an integer, or ``None``
    """
    if HAS_CUPY and isinstance(array, cp.ndarray):
        with array.device:
            stream = cp.cuda.get_current_stream().ptr
    elif HAS_TORCH and isinstance(array, torch.Tensor) and array.device.type == "cuda":
        stream = torch.cuda.current_stream(array.device).cuda_stream
    else:
        return None

    return stream if stream != 0 else None


class NeighborList:
    """
    A neighbor list calculator.
    """

    def __init__(
        self,
        *,
        cutoff: float,
        full_list: bool,
        sorted: bool = False,
        padded_to: Optional[int] = None,
        fixed_n_pairs: Optional[int] = None,
        skin: float = 0.0,
        algorithm: str = "auto",
        n_threads: int = 0,
    ):
        """
        :param cutoff: spherical cutoff for this neighbor list
        :param full_list: should we return each pair twice (as ``i-j`` and ``j-i``) or
            only once
        :param sorted: Should the neighbor list be sorted? If ``True``, the returned
            pairs will be sorted by the first point index (``i``). The order of the
            second point index (``j``) and shifts in the list of pairs is unspecified.
        :param algorithm: algorithm to use when computing the neighbor list. One of
            ``"auto"``, ``"brute_force"``, or ``"cell_list"``.
        :param padded_to: pad full lists so every point has exactly this many outgoing
            pairs, using ``(i, -1)`` pseudo-pairs with zero shift, distance and vector.
            Computing the list fails if a point has more neighbors than this, unless
            ``"n"`` is part of the requested ``quantities`` in :py:meth:`compute`. If
            set to ``None``, no padding is applied.
        :param fixed_n_pairs: pad the neighbor list to exactly this many pairs in total,
            adding ``(-1, -1)`` pseudo-pairs with zero shift, distance and vector after
            the actual pairs. Computing the list fails if there are more pairs than
            this, unless ``"n"`` is part of the requested ``quantities`` in
            :py:meth:`compute`. This can not be used together with ``padded_to``.
        :param skin: skin size for Verlet caching. A positive value enables caching the
            neighbor list until any atom moves farther than ``skin/2`` from its
            reference coordinates. A negative value sets the skin to an unspecified
            fraction of the cutoff that is optimal for the current implementation. Zero
            disables caching (the default).
        :param n_threads: number of CPU threads to use. Must be 0 or a positive integer.
            If set to 0, Vesin uses ``OMP_NUM_THREADS`` when set to a positive integer,
            and otherwise the number of available CPU cores.
        """
        self._lib = get_library()
        self.cutoff = float(cutoff)
        self.full_list = bool(full_list)
        self.sorted = bool(sorted)
        self.skin = float(skin)

        self._padded_to = 0
        if padded_to is not None:
            padded_to = int(padded_to)
            if padded_to <= 0:
                raise ValueError(
                    f"`padded_to` must be positive or None, got {padded_to}"
                )
            self._padded_to = padded_to

            if not self.full_list:
                raise ValueError("`padded_to != None` requires `full_list = true`")

        self._fixed_n_pairs = 0
        if fixed_n_pairs is not None:
            fixed_n_pairs = int(fixed_n_pairs)
            if fixed_n_pairs <= 0:
                raise ValueError(
                    f"`fixed_n_pairs` must be positive or None, got {fixed_n_pairs}"
                )

            if padded_to is not None:
                raise ValueError(
                    "`padded_to` and `fixed_n_pairs` can not be used together"
                )
            self._fixed_n_pairs = fixed_n_pairs

        self.algorithm = algorithm
        self.n_threads = int(n_threads)
        if self.n_threads < 0:
            raise ValueError("n_threads must be zero or a positive integer")

        self._neighbors = VesinNeighborList()

    def __del__(self):
        if hasattr(self, "_lib") and hasattr(self, "_neighbors"):
            self._lib.vesin_free(self._neighbors)

    @property
    def padded_to(self) -> Optional[int]:
        """Number of outgoing pairs each point is padded to, or ``None``."""
        if self._padded_to == 0:
            return None
        return self._padded_to

    @property
    def fixed_n_pairs(self) -> Optional[int]:
        """Total number of pairs the neighbor list is padded to, or ``None``."""
        if self._fixed_n_pairs == 0:
            return None
        return self._fixed_n_pairs

    @property
    def algorithm(self) -> str:
        """Get the current algorithm used for NL computation."""
        return self._algorithm

    @algorithm.setter
    def algorithm(self, value: str):
        """Set the algorithm to use for NL computation."""
        algorithm = value.lower()
        self._algorithm = algorithm
        if algorithm == "auto":
            self._c_algorithm = VesinAutoAlgorithm
        elif algorithm == "brute_force":
            self._c_algorithm = VesinBruteForce
        elif algorithm == "cell_list":
            self._c_algorithm = VesinCellList
        else:
            raise ValueError(
                f"Unknown algorithm '{algorithm}'. "
                "Must be one of 'auto', 'brute_force', or 'cell_list'."
            )

    def compute(
        self,
        points: "npt.ArrayLike",
        box: "npt.ArrayLike",
        periodic: Union[bool, Sequence[bool], "npt.ArrayLike"],
        quantities: str = "ij",
        copy=True,
    ) -> List[np.ndarray]:
        """
        Compute the neighbor list for the system defined by ``points``, ``box``, and
        ``periodic``; returning the requested ``quantities``.

        ``quantities`` can contain any combination of the following values:

        - ``"i"`` to get the index of the first point in the pair
        - ``"j"`` to get the index of the second point in the pair
        - ``"P"`` to get the indexes of the two points in the pair simultaneously
        - ``"S"`` to get the periodic shift of the pair
        - ``"d"`` to get the distance between points in the pair
        - ``"D"`` to get the distance vector between points in the pair
        - ``"n"`` to get the number of pairs in the neighbor list. If either
          ``fixed_n_pairs`` or ``padded_to`` are set and result in a capacity that is
          too small, the returned value of ``"n"`` is the required total capacity to
          hold all pairs, and all other outputs are filled with pseudo-pairs ``(-1,
          -1)`` and zero shifts, distances and vectors.

        The type of ``points`` decides where the calculation runs and the type of the
        outputs. With a numpy array (or anything that can be converted to one), the
        calculation runs on CPU and returns numpy arrays. With a cupy array or a torch
        tensor, the calculation runs on the device of ``points`` (CPU or CUDA) and
        returns arrays of the same type. CUDA calculations run on the current cupy or
        torch stream for this device.

        :param points: positions of all points in the system (this can be a cupy array,
            a torch tensor, or anything that can be converted to a numpy array)
        :param box: bounding box of the system, as a 3x3 matrix. This should be on the
            same device as ``points``.
        :param periodic: should we use periodic boundary conditions? This can be a
            single boolean to enable/disable periodic boundary conditions in all
            directions, or a sequence of three booleans (one for each direction).
        :param quantities: quantities to return, defaults to "ij"
        :param copy: should we copy the returned quantities, defaults to ``True``.
            Setting this to ``False`` might be a bit faster, but the returned arrays are
            view inside this class, and will be invalidated whenever this class is
            garbage collected or used to run a new calculation.

        :return: tuple of arrays as indicated by ``quantities``. The indexes of the
            points (``"i"``, ``"j"`` and ``"P"``) are ``int64`` arrays.
        """
        use_cupy = HAS_CUPY and isinstance(points, cp.ndarray)
        use_torch = HAS_TORCH and isinstance(points, torch.Tensor)

        if use_cupy:
            get_ptr_fn = _cupy_get_ptr
            as_array_fn = _cupy_asarray
            to_dtype_fn = _cupy_to_dtype
            float64_dtype = cp.float64
            int64_dtype = cp.int64
            bool_dtype = cp.bool_
            empty_array_fn = _cupy_empty
            ptr_to_array_fn = _ptr_to_cupy
            copy_array_fn = lambda arr: arr.copy()  # noqa: E731
        elif use_torch:
            get_ptr_fn = _torch_get_ptr
            as_array_fn = _torch_asarray
            to_dtype_fn = _torch_to_dtype
            float64_dtype = torch.float64
            int64_dtype = torch.int64
            bool_dtype = torch.bool
            empty_array_fn = _torch_empty
            ptr_to_array_fn = _ptr_to_torch
            copy_array_fn = lambda arr: arr.clone()  # noqa: E731
        else:
            # use numpy by default
            get_ptr_fn = _numpy_get_ptr
            as_array_fn = _numpy_asarray
            to_dtype_fn = _numpy_to_dtype
            float64_dtype = np.float64
            int64_dtype = np.int64
            bool_dtype = np.bool_
            empty_array_fn = _numpy_empty
            ptr_to_array_fn = _ptr_to_numpy
            copy_array_fn = lambda arr: arr.copy()  # noqa: E731

        options = VesinOptions()
        options.cutoff = self.cutoff
        options.full = self.full_list
        options.sorted = self.sorted
        options.return_shifts = "S" in quantities
        options.return_distances = "d" in quantities
        options.return_vectors = "D" in quantities
        options.algorithm = self._c_algorithm
        options.skin = self.skin
        options.n_threads = self.n_threads
        options.padded_to = self._padded_to

        if isinstance(periodic, (bool, np.bool_)):
            periodic = np.array([periodic, periodic, periodic], dtype=np.bool_)

        # Get device and data pointer
        device = _device_from_array(points)

        points = as_array_fn(points, device_like=None)
        box = as_array_fn(box, device_like=None)
        periodic = as_array_fn(periodic, device_like=points)
        periodic = to_dtype_fn(periodic, bool_dtype)

        if box.shape != (3, 3):
            raise ValueError("`box` must be a 3x3 matrix")

        if len(points.shape) != 2 or points.shape[1] != 3:
            raise ValueError("`points` must be a nx3 array")

        if periodic.shape != (3,):
            raise ValueError(
                "`periodic` must be a single boolean or a sequence of three "
                f"booleans, got {periodic} of type {type(periodic)}"
            )

        initial_dtype = points.dtype
        output_float_dtype = (
            initial_dtype
            if _is_floating_dtype(initial_dtype, use_torch=use_torch)
            else float64_dtype
        )
        if box.dtype != initial_dtype:
            raise RuntimeError(
                "`points` and `box` must have the same dtype, "
                f"got {points.dtype} and {box.dtype}"
            )

        points = to_dtype_fn(points, float64_dtype)
        box = to_dtype_fn(box, float64_dtype)

        if use_torch:
            if points.requires_grad or box.requires_grad:
                raise RuntimeError(
                    "NeighborList.compute does not support autograd for torch tensors"
                )

        points, points_ptr = get_ptr_fn(points, ctypes.c_double)
        box, box_ptr = get_ptr_fn(box, ctypes.c_double)
        periodic, periodic_ptr = get_ptr_fn(periodic, ctypes.c_bool)

        if self._neighbors.device.type != VesinUnknownDevice:
            if (
                self._neighbors.device.type != device.type
                or self._neighbors.device.device_id != device.device_id
            ):
                # Free previous allocation and reset to zeroed state
                self._lib.vesin_free(self._neighbors)
                ctypes.memset(
                    ctypes.byref(self._neighbors),
                    0,
                    ctypes.sizeof(self._neighbors),
                )

        # With padding or a fixed number of pairs, the maximal number of pairs is known
        # before the calculation, so vesin can write directly in arrays allocated
        # here.
        n_points = points.shape[0]
        if options.padded_to > 0:
            capacity = n_points * options.padded_to
        else:
            capacity = self._fixed_n_pairs
        pre_allocated = capacity > 0
        options.pre_allocated_outputs = pre_allocated
        if pre_allocated:

            def allocate(name, shape, dtype):
                array = empty_array_fn(shape, dtype=dtype, device_like=points)
                array, ptr = get_ptr_fn(array, dtype)
                field_type = dict(VesinNeighborList._fields_)[name]
                setattr(self._neighbors, name, ctypes.cast(ptr, field_type))
                return array

            # vesin stores pairs as `size_t`, and we return them as `int64` views
            # of the same memory (without copying the data). This makes the
            # `SIZE_MAX` index of padding pseudo-pairs read as -1.
            pairs = allocate("pairs", (capacity, 2), ctypes.c_size_t)
            pairs = pairs.view(int64_dtype)
            shifts = distances = vectors = None
            if options.return_shifts:
                shifts = allocate("shifts", (capacity, 3), ctypes.c_int32)
            if options.return_distances:
                distances = allocate("distances", (capacity,), ctypes.c_double)
            if options.return_vectors:
                vectors = allocate("vectors", (capacity, 3), ctypes.c_double)
            self._neighbors.length = capacity

        error_message = ctypes.c_char_p()
        status = self._lib.vesin_neighbors(
            points_ptr,
            n_points,
            box_ptr,
            periodic_ptr,
            device,
            _stream_from_array(points),
            options,
            ctypes.byref(self._neighbors),
            error_message,
        )

        # when the caller asks for the number of pairs, too small outputs are not an
        # error, they can look at the number of pairs to detect it
        too_small = status == VESIN_OUTPUT_TOO_SMALL and "n" in quantities
        if status != VESIN_SUCCESS and not too_small:
            raise RuntimeError(error_message.value.decode("utf8"))

        # Create arrays for the output data. If the outputs are too small, this is
        # the number of pairs they should be able to hold.
        n_pairs = self._neighbors.length

        if pre_allocated:
            # vesin only wrote the first `n_pairs` pairs (or none of them if the
            # outputs are too small), the remaining ones are filled with `(-1, -1)`
            # pseudo-pairs and zero shifts, distances and vectors. With `padded_to`,
            # vesin wrote all the pairs, and there is nothing to do here.
            n_written = 0 if too_small else n_pairs
            pairs[n_written:] = -1
            if shifts is not None:
                shifts[n_written:] = 0
            if distances is not None:
                distances[n_written:] = 0.0
            if vectors is not None:
                vectors[n_written:] = 0.0

            if distances is not None:
                distances = to_dtype_fn(distances, output_float_dtype)
            if vectors is not None:
                vectors = to_dtype_fn(vectors, output_float_dtype)

            # these arrays are owned by the caller, there is no need to copy
            # them. We still copy the `i`/`j` columns below to make them
            # contiguous.
            copy_owned = False
        elif n_pairs == 0:
            # Empty results -- use initial_dtype for floating-point arrays so
            # the caller gets the same dtype they passed in.
            pairs = empty_array_fn((0, 2), dtype=int64_dtype, device_like=points)
            shifts = empty_array_fn((0, 3), dtype=ctypes.c_int32, device_like=points)
            distances = empty_array_fn(
                (0,), dtype=output_float_dtype, device_like=points
            )
            vectors = empty_array_fn(
                (0, 3), dtype=output_float_dtype, device_like=points
            )
            copy_owned = copy
        else:
            copy_owned = copy
            # same as above, view the `size_t` pairs as `int64` without copying
            pairs = ptr_to_array_fn(
                self._neighbors.pairs,
                shape=(n_pairs, 2),
                dtype=ctypes.c_size_t,
                owner=self._neighbors,
                device=self._neighbors.device,
            ).view(int64_dtype)
            if "S" in quantities:
                shifts = ptr_to_array_fn(
                    self._neighbors.shifts,
                    shape=(n_pairs, 3),
                    dtype=ctypes.c_int32,
                    owner=self._neighbors,
                    device=self._neighbors.device,
                )
            if "d" in quantities:
                distances = ptr_to_array_fn(
                    self._neighbors.distances,
                    shape=(n_pairs,),
                    dtype=ctypes.c_double,
                    owner=self._neighbors,
                    device=self._neighbors.device,
                )
                distances = to_dtype_fn(distances, output_float_dtype)
            if "D" in quantities:
                vectors = ptr_to_array_fn(
                    self._neighbors.vectors,
                    shape=(n_pairs, 3),
                    dtype=ctypes.c_double,
                    owner=self._neighbors,
                    device=self._neighbors.device,
                )
                vectors = to_dtype_fn(vectors, output_float_dtype)

        # assemble output

        data = []
        if "n" in quantities:
            n_pairs_array = empty_array_fn((), dtype=int64_dtype, device_like=points)
            n_pairs_array[...] = n_pairs

        for quantity in quantities:
            if quantity == "P":
                if copy_owned:
                    data.append(copy_array_fn(pairs))
                else:
                    data.append(pairs)

            elif quantity == "i":
                if copy:
                    data.append(copy_array_fn(pairs[:, 0]))
                else:
                    data.append(pairs[:, 0])

            elif quantity == "j":
                if copy:
                    data.append(copy_array_fn(pairs[:, 1]))
                else:
                    data.append(pairs[:, 1])

            elif quantity == "S":
                if copy_owned:
                    data.append(copy_array_fn(shifts))
                else:
                    data.append(shifts)

            elif quantity == "d":
                if copy_owned:
                    data.append(copy_array_fn(distances))
                else:
                    data.append(distances)

            elif quantity == "D":
                if copy_owned:
                    data.append(copy_array_fn(vectors))
                else:
                    data.append(vectors)

            elif quantity == "n":
                data.append(n_pairs_array)

            else:
                raise ValueError(f"unexpected character in `quantities`: {quantity}")

        return tuple(data)


########################################################################################


def _numpy_asarray(array, device_like) -> np.ndarray:
    return np.asarray(array)


def _is_floating_dtype(dtype, use_torch: bool) -> bool:
    if use_torch:
        return dtype.is_floating_point
    return np.issubdtype(dtype, np.floating)


def _numpy_to_dtype(array: np.ndarray, dtype) -> np.ndarray:
    return array.astype(dtype)


def _numpy_empty(shape, dtype, device_like) -> np.ndarray:
    return np.empty(shape, dtype=dtype)


def _numpy_get_ptr(array: np.ndarray, dtype) -> (np.ndarray, POINTER):
    array = np.ascontiguousarray(array)
    return array, array.ctypes.data_as(POINTER(dtype))


def _ptr_to_numpy(ptr, shape, dtype, owner, device):
    """
    Helper to convert a ctypes pointer to a NumPy array.
    """
    assert device.type == VesinCPU, "Array is not on CPU"
    return np.ctypeslib.as_array(ctypes.cast(ptr, POINTER(dtype)), shape=shape)


########################################################################################


def _cupy_asarray(array, device_like) -> "cp.ndarray":
    if device_like is not None:
        with device_like.device:
            return cp.asarray(array)
    return cp.asarray(array)


def _cupy_to_dtype(array: "cp.ndarray", dtype) -> "cp.ndarray":
    return array.astype(dtype)


def _cupy_empty(shape, dtype, device_like) -> "cp.ndarray":
    with device_like.device:
        return cp.empty(shape, dtype=dtype)


def _cupy_get_ptr(array: "cp.ndarray", dtype) -> ("cp.ndarray", POINTER):
    array = cp.ascontiguousarray(array)
    ptr = ctypes.cast(ctypes.c_void_p(array.data.ptr), POINTER(dtype))
    return array, ptr


def _ptr_to_cupy(ptr, shape, dtype, owner, device):
    """
    Helper to convert a ctypes pointer to a CuPy array.
    """
    assert device.type == VesinCUDA, "Array is not on CUDA device"
    ptr_val = ctypes.cast(ptr, ctypes.c_void_p).value
    size = np.prod(shape) * ctypes.sizeof(dtype)
    mem = cp.cuda.memory.UnownedMemory(ptr_val, size, owner, device.device_id)
    return cp.ndarray(
        shape, dtype=CUPY_DTYPES[dtype], memptr=cp.cuda.MemoryPointer(mem, 0)
    )


########################################################################################


def _torch_asarray(array, device_like) -> "torch.Tensor":
    tensor = torch.as_tensor(array)
    if device_like is not None:
        return tensor.to(device=device_like.device)
    else:
        return tensor


def _torch_to_dtype(array: "torch.Tensor", dtype) -> "torch.Tensor":
    return array.to(dtype)


def _torch_empty(shape, dtype, device_like) -> "torch.Tensor":
    dtype = TORCH_DTYPES.get(dtype, dtype)
    return torch.empty(size=shape, dtype=dtype, device=device_like.device)


def _torch_get_ptr(array: "torch.Tensor", dtype) -> ("torch.Tensor", POINTER):
    array = array.contiguous()
    return array, ctypes.cast(ctypes.c_void_p(array.data_ptr()), POINTER(dtype))


class _CudaArrayInterface:
    """
    Minimal ``__cuda_array_interface__`` producer, used to hand a device pointer
    owned by vesin to another library without copying the data.

    This object keeps ``owner`` alive, and a consumer that imports the interface
    keeps this object alive in turn (``torch.as_tensor`` holds a reference to
    the producer), so the memory stays valid for as long as the array built from
    it -- with the same caveat as everywhere else here, that the next call to
    ``compute()`` may reallocate the underlying buffers.
    """

    def __init__(self, ptr, shape, dtype, owner):
        self._owner = owner

        address = ctypes.cast(ptr, ctypes.c_void_p).value
        assert address is not None, "can not share a NULL device pointer"

        self.__cuda_array_interface__ = {
            "shape": tuple(shape),
            "typestr": np.dtype(dtype).str,
            "data": (address, False),
            # our output arrays are always C-contiguous
            "strides": None,
            # vesin launches its kernels on the legacy default stream (1)
            "stream": 1,
            "version": 3,
        }


def _ptr_to_torch(ptr, shape, dtype, owner, device):
    """
    Helper to convert a ctypes pointer to a Torch tensor.
    """

    if device.type == VesinCPU:
        array = _ptr_to_numpy(ptr, shape, dtype, owner, device)
        return torch.from_numpy(array)
    elif device.type == VesinCUDA:
        # torch ignores the "stream" field in the cuda array interface, so we explicitly
        # synchronize if the code is using a non-default stream.
        current = torch.cuda.current_stream(device.device_id)
        default = torch.cuda.default_stream(device.device_id)
        if current != default:
            current.wait_stream(default)

        return torch.as_tensor(_CudaArrayInterface(ptr, shape, dtype, owner))
    else:
        raise RuntimeError("Unknown device for torch tensor")
