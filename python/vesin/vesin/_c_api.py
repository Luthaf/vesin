import ctypes
from ctypes import POINTER


VesinDeviceKind = ctypes.c_int
VesinUnknownDevice = 0
VesinCPU = 1
VesinCUDA = 2

VESIN_SUCCESS = 0
VESIN_FAILURE = 1
VESIN_OUTPUT_TOO_SMALL = 2

VesinAlgorithm = ctypes.c_int
VesinAutoAlgorithm = 0
VesinBruteForce = 1
VesinCellList = 2


class VesinDevice(ctypes.Structure):
    _fields_ = [
        ("type", VesinDeviceKind),
        ("device_id", ctypes.c_int),
    ]


class VesinOptions(ctypes.Structure):
    _fields_ = [
        ("cutoff", ctypes.c_double),
        ("full", ctypes.c_bool),
        ("sorted", ctypes.c_bool),
        ("padded_to", ctypes.c_size_t),
        ("algorithm", VesinAlgorithm),
        ("skin", ctypes.c_double),
        ("n_threads", ctypes.c_int32),
        ("return_shifts", ctypes.c_bool),
        ("return_distances", ctypes.c_bool),
        ("return_vectors", ctypes.c_bool),
        ("pre_allocated_outputs", ctypes.c_bool),
    ]


class VesinNeighborList(ctypes.Structure):
    # All the array pointers are declared as `void*` instead of their actual type, so
    # that they can be used directly as integer addresses. Creating and casting typed
    # ctypes pointers is slow enough to be noticeable when running on small systems.
    _fields_ = [
        ("length", ctypes.c_size_t),
        ("device", VesinDevice),
        ("pairs", ctypes.c_void_p),  # size_t (*)[2]
        ("shifts", ctypes.c_void_p),  # int32_t (*)[3]
        ("distances", ctypes.c_void_p),  # double*
        ("vectors", ctypes.c_void_p),  # double (*)[3]
        ("opaque", ctypes.c_void_p),
    ]


def setup_functions(lib):
    lib.vesin_free.argtypes = [POINTER(VesinNeighborList)]
    lib.vesin_free.restype = None

    lib.vesin_neighbors.argtypes = [
        ctypes.c_void_p,  # points, const double (*)[3]
        ctypes.c_size_t,  # n_points
        ctypes.c_void_p,  # box, const double[3][3]
        ctypes.c_void_p,  # periodic, const bool[3]
        VesinDevice,  # device
        ctypes.c_void_p,  # stream
        VesinOptions,  # options
        POINTER(VesinNeighborList),  # neighbors
        POINTER(ctypes.c_char_p),  # error_message
    ]
    lib.vesin_neighbors.restype = ctypes.c_int
