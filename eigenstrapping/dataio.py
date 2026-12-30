"""
Reading brain maps and surfaces from arrays and files
"""
from pathlib import Path

import nibabel as nib
import numpy as np

from .utils import is_string_like


def dataio(x):
    """
    Get a brain map as an array, from memory or from a file.

    Parameters
    ----------
    x : np.ndarray or str
        An array, which is returned as it is, or the name of a file. ``.npy``
        files are memory-mapped, ``.txt`` files are read as text and all others
        are passed to :func:`load`.

    Returns
    -------
    np.ndarray
        The brain map

    Raises
    ------
    TypeError
        `x` is neither an array nor a string
    FileExistsError
        There is no file called `x`
    RuntimeError
        The file has no content
    ValueError
        The file has a format that cannot be read

    """
    if isinstance(x, np.ndarray):
        return x
    if not is_string_like(x):
        raise TypeError(f'a brain map must be an array or a filename, not {type(x)}')

    path = Path(x)
    if not path.exists():
        raise FileExistsError(f'no such file: {path}')
    if not path.stat().st_size:
        raise RuntimeError(f'nothing to read, file has zero size: {path}')

    if path.suffix == '.npy':
        return np.load(path, mmap_mode='r')
    if path.suffix == '.txt':
        return np.loadtxt(path).squeeze()
    try:
        return load(x)
    except TypeError as error:
        raise ValueError(f'cannot read a brain map from a "{path.suffix}" file') from error


def load(filename):
    """
    Read a brain map from any image that nibabel can open.

    Parameters
    ----------
    filename : str
        GIFTI file, of which the first data array is read, or an image on a
        regular grid or in CIFTI-2 format, which is read whole.

    Returns
    -------
    np.ndarray
        The brain map, without dimensions of length one if not from GIFTI

    Raises
    ------
    TypeError
        The image has no data that can be used

    """
    image = nib.load(filename)
    if hasattr(image, 'darrays'):
        return image.darrays[0].data
    if hasattr(image, 'dataobj'):
        return np.asanyarray(image.dataobj).squeeze()
    raise TypeError(f'no data arrays in {filename}')


def load_surface(filename):
    """
    Read a surface mesh from a GIFTI file.

    Parameters
    ----------
    filename : str
        Name of the surface file

    Returns
    -------
    vertices : np.ndarray of shape (n_vertices, 3)
        Coordinates of the vertices
    faces : np.ndarray of shape (n_faces, 3)
        Vertices of each triangle

    """
    vertices, faces = nib.load(filename).darrays[:2]
    return vertices.data, faces.data
