.. _benchmarks:

Benchmarks
==========

Here are some benchmarks comparing the following neighbor list implementations:
vesin, `ase`_, `nvalchemi`_, `pymatgen`_, `matscipy`_, `matscipy-neighbours`_,
`sisl`_, `NNPOps`_, `mlipops`_, and `kups`_. The code defining these benchmarks
is available on `GitHub <bench-code_>`_; the results below are for an AMD EPYC
9334 CPU and an NVIDIA H100 GPU.

.. _ase: https://docs.ase-lib.org/ase/neighborlist.html
.. _nvalchemi: https://nvidia.github.io/nvalchemi-toolkit-ops/main/userguide/components/neighborlist.html
.. _pymatgen: https://pymatgen.org/pymatgen.core.html#pymatgen.core.structure.IStructure.get_neighbor_list
.. _matscipy: http://libatoms.github.io/matscipy/tools/neighbour_list.html
.. _matscipy-neighbours: https://libatoms.github.io/matscipy-neighbours/
.. _sisl: https://zerothi.github.io/sisl/api/geom/generated/sisl.geom.NeighborFinder.html
.. _NNPOps: https://github.com/openmm/NNPOps/
.. _mlipops: https://openmm.github.io/mlipops/latest/generated/mlipops.NeighborList.html
.. _kups: https://cusp-ai-oss.github.io/kUPS/reference/kups/core/neighborlist/
.. _bench-code: https://github.com/Luthaf/vesin/blob/main/benchmarks/


In all figures, missing points after a ``x`` indicate that a specific code could
not run the calculation (for example, NNPOps requires the cell to be twice the
cutoff in size, and can't run with large cutoffs and small cells).

.. figure:: benchmark_diamond.png
    :align: center

    Orthorhombic diamond supercells, with rattled atomic positions.

--------------------------------------------------------------------------------

.. figure:: benchmark_triclinic.png
    :align: center

    Very slanted triclinic supercells, with rattled atomic positions.

--------------------------------------------------------------------------------

.. figure:: benchmark_nanodroplet.png
    :align: center

    Non-periodic nanodroplets, up to one million atoms.

--------------------------------------------------------------------------------

.. figure:: benchmark_graphite.png
    :align: center

    Partially periodic graphite slabs

--------------------------------------------------------------------------------

.. figure:: benchmark_protein.png
    :align: center

    Proteins partially solvated with a small water shell
