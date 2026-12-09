# Vesin: fast neighbor lists for atomistic systems

[![Documentation](https://img.shields.io/badge/docs-latest-brightgreen.svg)](http://luthaf.fr/vesin/)
![Tests](https://img.shields.io/github/check-runs/Luthaf/vesin/main?logo=github&label=tests)

| English 🇺🇸⁠/⁠🇬🇧 | Occitan <img src="https://raw.githubusercontent.com/Luthaf/vesin/main/docs/src/static/images/Occitan.png" width=18> | Arpitan <img src="https://raw.githubusercontent.com/Luthaf/vesin/main/docs/src/static/images/Arpitan.png" width=18> | French 🇫🇷 | Gallo‑Italic <img src="https://raw.githubusercontent.com/Luthaf/vesin/main/docs/src/static/images/Lombardy.png" width=18> | Catalan <img src="https://raw.githubusercontent.com/Luthaf/vesin/main/docs/src/static/images/Catalan.png" width=18> | Spanish 🇪🇸 | Italian 🇮🇹 |
|------------------|----------|-----------|----------|--------------|---------|------------|------------|
| neighbo(u)r      | vesin    | vesin     | voisin   | visin        | veí     | vecino     | vicino     |


Vesin is a fast and easy to use library computing neighbor lists for atomistic
systems, with CPU and GPU support. We provide an interface for the following
programming languages and frameworks:

- C and C++. The code can be used as an external library, or included as a
  single file and built directly by your own build system;
- Fortran;
- Python;
- PyTorch, supporting both `torch.compile` and TorchScript;
- Jax

### Installation

To use the code from Python, you can install it with `pip`:

```
pip install vesin
pip install vesin-torch  # for PyTorch support
pip install vesin-jax    # for Jax support
```

See the [documentation](https://luthaf.fr/vesin/latest/index.html#installation)
for more information on how to install the code and use it.

### Usage instruction

The main entry point for all the Python interfaces is the `NeighborList`
calculator class:

```py
import numpy as np
from vesin import NeighborList
# from vesin_jax import NeighborList  # for Jax support
# from vesin_torch import NeighborList  # for PyTorch support

positions = [
    (0, 0, 0),
    (0, 1.3, 1.3),
]
box = 3.2 * np.eye(3)

calculator = NeighborList(cutoff=4.2, full_list=True)
i, j, S, d = calculator.compute(
    points=positions,
    box=box,
    periodic=True,
    quantities="ijSd",
)
```

Supported `quantities` are:

- `i`: indices of the first point in each pair
- `j`: indices of the second point in each pair
- `S`: periodic shift vectors for each pair
- `P`: array of shape `(N, 2)` containing both `i` and `j` indices for each pair
- `d`: scalar distance between the points in each pair
- `D`: distance vectors for each pair
- `n`: single integer giving the total number of pairs

The full API and usage instructions for all supported languages are available in
the [documentation](https://luthaf.fr/vesin/latest/index.html).

### Benchmarks

You can find below benchmark result computing neighbor lists for increasingly
large diamond supercells, using an AMD EPYC 9334 CPU and an NVIDIA H100 GPU. You
can run this benchmark on your system with `python -m benchmarks.run` (from the
repository root). Cross on points indicate that a specific code could not run
the calculation after or before the cross (for example, NNPOps requires the cell
to be twice the cutoff in size, and can't run with large cutoffs and small
cells).

![Benchmarks](https://raw.githubusercontent.com/Luthaf/vesin/main/docs/src/benchmark_diamond.png)

For benchmarks on other systems (proteins, partially periodic systems, …), see the [documentation](https://luthaf.fr/vesin/latest/benchmarks.html).

## License

Vesin is distributed under the [3 clauses BSD license](https://github.com/Luthaf/vesin/blob/main/LICENSE). By
contributing to this code, you agree to distribute your contributions under the
same license.

## Citation

If you found ``vesin`` useful, you can cite the article where it was presented
(<http://doi.org/10.1063/5.0304911>) as

```bibtex
@article{metatensor-and-metatomic,
  title = {Metatensor and Metatomic: Foundational Libraries for Interoperable Atomistic Machine Learning},
  volume = {164},
  ISSN = {1089-7690},
  url = {http://doi.org/10.1063/5.0304911},
  DOI = {10.1063/5.0304911},
  number = {6},
  journal = {The Journal of Chemical Physics},
  publisher = {AIP Publishing},
  author = {Bigi, Filippo and Abbott, Joseph W. and Loche, Philip and Mazitov, Arslan and Tisi, Davide and Langer, Marcel F. and Goscinski, Alexander and Pegolo, Paolo and Chong, Sanggyu and Goswami, Rohit and Febrer, Pol and Chorna, Sofiia and Kellner, Matthias and Ceriotti, Michele and Fraux, Guillaume},
  year = {2026},
  month = Feb
}
```
