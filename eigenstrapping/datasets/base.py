#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data fetchers
"""

import os.path as op
from pathlib import Path
import shutil

import numpy as np
from neuromaps import datasets, images
import nibabel as nib
from .utils import (get_data_dir, _groupby_match,
                    get_dataset_info, _match_files)
from ..dataio import dataio

try:  # Nilearn <=0.10 exposed a private ``fetch_single_file`` helper in
    # ``nilearn.datasets._utils``. This was removed in newer versions in
    # favour of ``_fetch_file`` in ``nilearn.datasets.utils``. Import from the
    # new location and fallback for older releases if needed.
    from nilearn.datasets.utils import _fetch_file
    fetch_single_file = _fetch_file  # backwards compat alias
except Exception:  # pragma: no cover - maintain previous import path
    from nilearn.datasets._utils import fetch_single_file  # type: ignore

try:  # pragma: no cover - optional dependency
    import gdown
except Exception:  # pragma: no cover
    gdown = None

def load_surface_examples(data_dir=None, with_surface=False):
    """
    Downloads all surface files for fsaverage5 space

    Parameters
    ----------
    data_dir : str, optional
        Folder for downloaded files, see :func:`fetch_data`
    with_surface : str, optional
        Flag whether to return the surfaces or not. Default False.

    Returns
    -------
    tuple of ndarrays
        Maps, emodes, and evals for left and right hemispheres.

    """

    space = 'fsaverage'
    version = 'fsaverage5'
    den = '10k'
    
    surfs = [None] * 2
    data = [None] * 2
    emodes = [None] * 2
    evals = [None] * 2
    masks = [None] * 2
    for i, side in enumerate(['lh', 'rh']):
        if side == 'lh':
            hemi = 'L'
        else:
            hemi = 'R'

        surfs[i] = fetch_data(name='surfaces', space=space, den=den,
                              hemi=side, data_dir=data_dir)
        data[i] = nib.load(datasets.fetch_annotation(source='abagen', hemi=hemi, return_single=True)).agg_data()
        emodes_file = fetch_data(name='eigenmodes', space=space, den=den, hemi=side,
                   format='emodes', data_dir=data_dir)
        emodes[i] = np.loadtxt(emodes_file)
        evals_file = fetch_data(name='eigenmodes', space=space, den=den, hemi=side,
                   format='evals', data_dir=data_dir)
        evals[i] = np.loadtxt(evals_file)
        masks[i] = nib.load(getattr(getattr(datasets.fetch_fsaverage(density='10k'), 'medial'), hemi)).agg_data() 
        data[i][~masks[i]] = np.nan
    
    if with_surface:
        return surfs[0], surfs[1], data[0], data[1], emodes[0], emodes[1], evals[0], evals[1]
    
    return data[0], data[1], emodes[0], emodes[1], evals[0], evals[1]

def load_genepc(join=False):
    """
    Download and return the Allen Human Brain Atlas gene PC1 in
    fsaverage5 space.

    Parameters
    ----------
    join : bool, optional
        If True, return both hemispheres in one array. If False, return
        two hemispheres separately. Default is False.

    Returns
    -------
    tuple of ndarrays of shape (10242,) (10242,)
        if join is True then returns ndarray of shape (20484,)
        Gene PC1 data in fsaverage5 space
    """
    genepc = datasets.fetch_annotation(desc='genepc1', return_single=True)
    data = images.load_data(genepc)
    
    if join:
        return data
    
    data_lh, data_rh = data.reshape((2, 10242))
    
    return data_lh, data_rh

def load_distmat(space='fsaverage', den='10k', data_dir=None, hemi='lh', sort=False):
    """
    Downloads geodesic distance matrices. With `sort=True`, each row is sorted,
    and the sorted matrix and its index are returned as memory-mapped arrays, as
    needed to calculate variograms (see :func:`txt2memmap`). With `sort=False`,
    the name of the downloaded file is returned.

    Parameters
    ----------
    space : str, optional
        Which space of the files to get. Default is 'fsaverage5'
    data_dir : str, optional
        Folder for downloaded files, see :func:`fetch_data`
    hemi : str, optional
        Which hemisphere to load data for. Default 'lh'
    parcellated : bool, optional
        If True, return parcellated format of distance matrix. If False, return
        sorted dense distance matrix.
    sort : bool, optional
        If True, return sorted dense distance matrix and index memory-mapped using
        `.utils.txt2memmap()` for variogram calculation. Does nothing if
        `parcellation` is passed.
        
    Returns
    -------
    if parcellated:
        ndarray
            Parcellated distance matrix
    else:
        if sort:
            tuple of ndarrays
                Sorted distance matrix and index for hemisphere in 'lh'
        else:
            ndarray
            Dense geodesic distance matrix

    """
    # rm parcellated?
    # if parcellated:
    #     distmat = fetch_data(name='distmat', space=space, den=den,
    #                          hemi=hemi, format='parc')
    #     return distmat
    
    distmat = fetch_data(name='distmat', space=space, den=den,
                         hemi=hemi, format='dense', data_dir=data_dir)
    
    if sort:
        outfiles = txt2memmap(distmat, get_data_dir(data_dir))
        D = load_memmap(outfiles['distmat'])
        index = load_memmap(outfiles['index'])
            
        return D, index
    
    else:
        return distmat

def load_subcort(structure='tha', data_dir=None):
    """
    Loads all the files for the subcortical structures used in the paper -
    cortical-subcortical gradients and the subcortical ROIs from the 25% 
    probability Harvard-Oxford atlas.

    Parameters
    ----------
    structure : str, optional
        Which subcortical structure to return. Options are 'tha', 'hippo' or 'stri'.
        Default is 'tha'.

    Returns
    -------
    data : nib.Nifti1Image
        Subcortical data of cortico-subcortical gradients in MNI152 space.
    mask : nib.Nifti1Image
        Mask image of subcortical structure in MNI152 space (i.e., 1 inside 
        structure and 0 outside structure)

    """
    
    path = op.dirname(__file__)
    data = op.join(path, 'HarvardOxford', f'hcp_{structure}-lh_gradient_1.txt')
    mask = op.join(path, 'HarvardOxford', f'hcp_{structure}-lh_thr25.nii.gz')

    return data, mask

def load_native_tutorial(data_dir=None):
    """
    Download HCP native surface and data for demonstration purposes.

    Parameters
    ----------
    data_dir : str, optional
        Path to use . The default is Npne.

    Returns
    -------
    native : dict
        Dictionary of filenames 

    """
    path = op.dirname(__file__)
    native_surface = op.join(path, 'HCP', '102816.L.midthickness_MSMAll.164k_fs_LR.surf.gii')
    native_thickness = op.join(path, 'HCP', '102816.L.MyelinMap_BC.164k_fs_LR.func.gii')
    native_myelin = op.join(path, 'HCP', '102816.L.corrThickness.164k_fs_LR.shape.gii')
    
    return {'surface' : native_surface, 'thickness' : native_thickness, 'myelin': native_myelin}

def _download(entry, target, verbose=1):
    """ Download the file described by `entry` to the path `target` """
    url = entry.get('redir') or entry['url']
    target.parent.mkdir(parents=True, exist_ok=True)
    
    if 'drive.google.com' in url:
        if gdown is None:
            raise ImportError('Downloading from Google Drive requires `gdown`')
        gdown.download(url, str(target), quiet=verbose == 0, fuzzy=True)
    else:
        downloaded = fetch_single_file(url, target.parent, verbose=verbose,
                                       md5sum=entry['checksum'])
        shutil.move(str(downloaded), target)

def fetch_data(*, name=None, space=None, den=None, res=None, hemi=None,
                   tags=None, format=None, data_dir=None, verbose=1):
    """
    Download the files of a dataset that have the requested properties. Files
    that were downloaded before are not downloaded again.

    Parameters
    ----------
    name : str
        Dataset: 'surfaces', 'eigenmodes', 'distmat', 'brainmaps', 'masks' or
        'mediallabel'
    space, den, res, hemi, tags, format : str or list of str, optional
        Accepted values of each property, or 'all'. Properties that are not
        given are not used to choose files, but at least one is needed.
    data_dir : str, optional
        Folder for downloaded files. Default is the one named by the environment
        variable EIGEN_DATA or, without that, ``~/eigenstrapping-data``
    verbose : int, optional
        How much to print, from 0 for nothing. Default 1

    Returns
    -------
    str or list of str or dict
        Name of the file, if only one was found. Otherwise the names of all
        files, in a dictionary with keys (space, den or res) if these differ.

    """
    wanted = dict(space=space, den=den, res=res, hemi=hemi, tags=tags, format=format)
    if all(value is None for value in wanted.values()):
        raise ValueError(f'choose files with at least one of {", ".join(wanted)}, '
                         'which can be "all"')

    folder = Path(get_data_dir(data_dir))
    entries = _match_files(get_dataset_info(name), **wanted)
    if verbose > 1:
        print(f'{len(entries)} files found')

    files = []
    for entry in entries:
        target = folder / entry['rel_path'] / entry['fname']
        if not target.exists():
            _download(entry, target, verbose=verbose)
        files.append(str(target))
    
    return files[0] if len(files) == 1 else _groupby_match(files)

def txt2memmap(dist_file, output_dir, prefix=None, suffix=None, maskfile=None, delimiter=' '):
    """
    Convert a distance matrix in a text file to the two memory-mapped arrays
    needed for variograms: the distances from each vertex in increasing order,
    and the vertices that they belong to.

    Parameters
    ----------
    dist_file : str
        Text file with one row of the square matrix on each line
    output_dir : str
        Existing folder for the output, which is written to the files
        ``{prefix}distmat{suffix}.npy`` and ``{prefix}index{suffix}.npy``
    prefix, suffix : str, optional
        Text to add to the names of the output files
    maskfile : np.ndarray or str, optional
        Array or file that is not zero at the vertices to leave out. This is
        also written to ``mask.txt`` in `output_dir`.
    delimiter : str, optional
        Character between the numbers in `dist_file`. Default is a space

    Returns
    -------
    dict
        Names of the output files, with keys 'distmat' and 'index'

    Raises
    ------
    IOError
        `output_dir` does not exist
    ValueError
        `maskfile` does not have one value for each row of the matrix
    RuntimeError
        The matrix is not square

    """
    folder = Path(output_dir)
    if not folder.is_dir():
        raise IOError(f'no such folder: {folder}')

    n = _count_lines(dist_file)
    keep = np.ones(n, dtype=bool)
    if maskfile is not None:
        keep = ~np.ravel(dataio(maskfile)).astype(bool)
        if len(keep) != n:
            raise ValueError(f'the mask has {len(keep)} values, but {dist_file} has {n} rows')
        np.savetxt(folder / 'mask.txt', ~keep, fmt='%d')

    names = {kind: str(folder / f'{prefix or ""}{kind}{suffix or ""}.npy')
             for kind in ('distmat', 'index')}
    size = int(np.count_nonzero(keep))
    distmat, index = (
        np.lib.format.open_memmap(names[kind], mode='w+', dtype=dtype, shape=(size, size))
        for kind, dtype in (('distmat', np.float32), ('index', np.int32)))

    # one row at a time, since the matrix may not fit in memory
    with open(dist_file) as lines:
        rows = (line for line, kept in zip(lines, keep) if kept)
        for i, line in enumerate(rows):
            distances = np.array(line.strip().split(delimiter), dtype=np.float32)
            if len(distances) != n:
                raise RuntimeError(f'the matrix in {dist_file} is not square')
            distances = distances[keep]
            index[i] = distances.argsort()
            distmat[i] = distances[index[i]]
    distmat.flush()
    index.flush()

    return names

def load_memmap(filename):
    """
    Open an array in a ``.npy`` file without reading it into memory.

    Parameters
    ----------
    filename : str
        Name of the file, e.g. from :func:`txt2memmap`

    Returns
    -------
    np.memmap
        The array, which is read-only

    """
    return np.load(filename, mmap_mode='r')

def _count_lines(filename):
    """ Number of lines in a file that have any content """
    with open(filename, 'rb') as lines:
        return sum(1 for line in lines if line.strip())
