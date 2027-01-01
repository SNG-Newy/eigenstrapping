
|

.. image:: https://zenodo.org/badge/710175458.svg
  :target: https://zenodo.org/doi/10.5281/zenodo.10218973
  :alt: Zenodo DOI

.. image:: https://img.shields.io/pypi/v/eigenstrapping
   :target: https://pypi.python.org/pypi/eigenstrapping/
   :alt: Latest PyPI version

.. image:: https://github.com/SNG-newy/eigenstrapping/actions/workflows/tests.yml/badge.svg
  :target: https://github.com/SNG-newy/eigenstrapping/actions/workflows/tests.yml
  :alt: run-tests status

.. image:: https://github.com/SNG-newy/eigenstrapping/actions/workflows/docs.yml/badge.svg
  :target: https://eigenstrapping.readthedocs.io/en/latest/
  :alt: deploy-docs status

|

The ``eigenstrapping`` toolbox is designed to help researchers generate
statistically-rigorous models for null hypothesis testing between brain maps using
non-local spectral shape descriptors - or geometric eigenmodes.
Documentation can be found `here <https://eigenstrapping.readthedocs.io/en/latest/>`_.

Now in Imaging Neuroscience! `<https://doi.org/10.1162/IMAG.a.71>`_

.. image:: https://raw.githubusercontent.com/SNG-Newy/eigenstrapping/main/docs/_static/main_figure.jpg
  :scale: 20%
  :align: center

Features
--------

- A growing library of eigenmodes of standard surfaces and surface densities (fsaverage, fsLR)
- Cortical and subcortical null models for assessing statistical correspondence between brain maps
- Generation of geometric eigenmodes on user-derived surfaces
- Checks on the assumptions of a test: whether a map is homogeneous
  (``SurfaceEigenstrapping.homogeneity_test``), and a p-value that holds if either map is modelled
  correctly (``eigenstrapping.stats.compare_maps_both``)

When is the test exact?
-----------------------

Eigenstrapped surrogates are exchangeable with the observed map if and only if its scaled
coefficients are rotationally invariant within each eigengroup. The test is then exact for any
statistic, without assuming normality. In practice this means that the variance and smoothness of
the map should not differ systematically between regions. Only the map being randomised has to
meet this condition.

The proofs are written in `Lean 4 <https://lean-lang.org/>`_, which checks every step, and are in
`eigenstrapping-analysis <https://github.com/SNG-Newy/eigenstrapping-analysis/tree/main/lean-pkg>`_. The
`README <https://github.com/SNG-Newy/eigenstrapping-analysis/blob/main/lean-pkg/README.md>`_ there lists
what is proved, what is taken as given, and how to build it.


Installation Guide
------------------

Eigenstrapping is available in Python 3.7+. MATLAB version coming soon!

Installation
============

Install the latest version from GitHub with ``pip``: ::

    pip install git+https://github.com/SNG-Newy/eigenstrapping@v0.2

v0.2 is not on PyPI yet, so ``pip install eigenstrapping`` installs v0.1. Please use v0.2 instead. In v0.1,
p-values with ``permute=True`` are likely to be too small (see the
`release notes <https://github.com/SNG-Newy/eigenstrapping/releases/tag/v0.2>`_).

Dependencies
============

To run eigenstrapping, the following Python packages are required (these should be automatically installed with the above command(s), as listed in the ``requirements.txt`` file):

* `numpy <https://numpy.org/>`_
* `scipy <https://scipy.org/scipylib/index.html>`_
* `scikit-learn <https://scikit-learn.org/stable/>`_
* `lapy <https://github.com/DeepMI/lapy>`_
* `matplotlib <https://matplotlib.org/>`_
* `nibabel <https://nipy.org/nibabel/index.html>`_
* `nilearn <https://nilearn.github.io/>`_
* `pandas <https://pandas.pydata.org/>`_
* `gdown <https://pypi.org/project/gdown/>`_ (optional, required for Google Drive downloads)
* `brainspace <https://github.com/MICA-MNI/BrainSpace/tree/master/>`_

``nibabel`` and ``nilearn`` are required for surfaces and volumes. ``matplotlib``
is only required for fitting plots in `eigenstrapping.fit` and some of the surface
plotting functions. Future improvements will reduce the number of dependencies
needed.

Important additional dependencies
=================================

In order to avail the user of the volumetric pipeline, the following packages must be installed and sourced correctly:

* `Connectome Workbench <https://www.humanconnectome.org/software/connectome-workbench>`_
* `FreeSurfer 6.0.0+ <https://surfer.nmr.mgh.harvard.edu/fswiki/DownloadAndInstall>`_
* `gmsh <https://gmsh.info/>`_

Optional dependencies
=====================

In order to speed up calculation of eigenmodes, you can utilize ``scikit-sparse`` libraries
to use Cholesky decomposition rather than LU decomposition. If these libraries are already
installed, the functions in ``eigenstrapping`` will automagically recognize this and use these
libraries, without the user specifying (as default behavior, this can be turned off.

You can install these libraries by following the instructions: `scikit-sparse <https://github.com/scikit-sparse/scikit-sparse>`_.

Citing
------

When using ``eigenstrapping``, please cite the following manuscript:

* Nikitas C. Koussis, James C. Pang, Richa Phogat, Jayson Jeganathan, Bryan Paton, Alex Fornito, P.A. Robinson, Bratislav Misic, Michael Breakspear; Generation of surrogate brain maps preserving spatial autocorrelation through random rotation of geometric eigenmodes. Imaging Neuroscience 2025; 3 IMAG.a.71. doi: `<https://doi.org/10.1162/IMAG.a.71>`_

The core functions expand on code from `BrainEigenmodes <https://github.com/NSBLab/BrainEigenmodes>`_, please cite their work if you use our code:

* Geometric constraints on human brain function. Pang, J. C., Aquino, K. M., Oldehinkel, M., Robinson, P. A., Fulcher, B. D., Breakspear, M., & Fornito, A. (2023). Nature, 1-9. `<https://doi.org/10.1038/s41586-023-06098-1>`_

Please also cite the papers for the method that we use to calculate eigenmodes on the surface:

* Laplace-Beltrami spectra as 'Shape-DNA' of surfaces and solids. Reuter M, Wolter F-E, Peinecke N. Computer-Aided Design. 2006;38(4):342-366. `<http://dx.doi.org/10.1016/j.cad.2005.10.011>`_

* BrainPrint: a discriminative characterization of brain morphology. Wachinger C, Golland P, Kremen W, Fischl B, Reuter M. Neuroimage. 2015;109:232-48. `<http://dx.doi.org/10.1016/j.neuroimage.2015.01.032>`_ `<http://www.ncbi.nlm.nih.gov/pubmed/25613439>`_

And if you use the Heat Kernel for Geodesics method in ``eigenstrapping.geometry.geodesic_distmat``:

* Crane, K., Weischedel, C., & Wardetzky, M. (2013). Geodesics in heat: A new approach to computing distance based on heat flow. ACM Transactions on Graphics (TOG), 32(5), 1-11. `<https://arxiv.org/pdf/1204.6216>`_

License information
-------------------

``eigenstrapping``, including its documentation, is licensed under the
Creative Commons Attribution-NonCommercial 4.0 International License (``CC BY-NC 4.0``).
The full text is in the `LICENSE <https://github.com/SNG-Newy/eigenstrapping/blob/main/LICENSE>`_ file.

Some functions come from other projects and stay under the licenses of those projects, which are
listed in `NOTICE.md <https://github.com/SNG-Newy/eigenstrapping/blob/main/NOTICE.md>`_. The example
data stay under the terms of their sources.
