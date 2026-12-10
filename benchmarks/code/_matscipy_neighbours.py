import numpy as np

from ._base import NeighborList


class MatscipyNeighboursNeighborList(NeighborList):
    name = "matscipy-neighbours"
    # the wheels on PyPI are CPU-only, running on CUDA requires building the
    # package from source with `-C cmake.define.ENABLE_CUDA=ON`
    devices = ("cpu", "cuda")
    full_list = (True,)

    @classmethod
    def version(cls):
        import matscipy_neighbours

        return matscipy_neighbours.__version__

    def __init__(self, atoms, cutoff, full_list, device="cpu"):
        super().__init__(atoms, cutoff, full_list, device)
        if not full_list:
            raise NotImplementedError(
                "matscipy-neighbours only supports full_list=True"
            )

        self.cutoff = float(cutoff)
        self.cell = np.array(atoms.cell[:])
        self.pbc = atoms.pbc

        if device == "cuda":
            import torch

            # passing a torch tensor makes matscipy-neighbours use the GPU
            # backend, and return torch tensors on the same device
            self.positions = torch.tensor(atoms.positions, device="cuda")
            self.array_namespace = torch
        else:
            self.positions = atoms.positions
            self.array_namespace = None

    def run(self):
        import matscipy_neighbours

        i, j, S, d = matscipy_neighbours.neighbour_list(
            "ijSd",
            cutoff=self.cutoff,
            positions=self.positions,
            cell=self.cell,
            pbc=self.pbc,
            array_namespace=self.array_namespace,
        )
        # len() does not sync on CUDA, and benchmark() never calls
        # torch.cuda.synchronize()
        if self.device == "cuda":
            import torch

            torch.cuda.synchronize()
        return len(i)
