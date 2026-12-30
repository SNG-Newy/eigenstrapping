#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Finding the files of the datasets, which are listed in osf.json
"""
import json
import os
from pathlib import Path

FILE_LIST = Path(__file__).with_name('osf.json')

def _as_list(value):
    """ Put a single value in a list, and leave lists as they are """
    return [value] if isinstance(value, str) else list(value)

def _file_url(address):
    """
    Web address of a file. In osf.json this is a string, or a list of the OSF
    project, storage provider and file ID.
    """
    if address is None or isinstance(address, str):
        return address
    
    project, provider, file_id = address
    if provider == 'googledrive':
        return f'https://osf.io/download/{file_id}'
    
    return f'https://files.osf.io/v1/resources/{project}/providers/{provider}/{file_id}'

def _groupby_match(fnames):
    """
    Sort files by the space and density (or resolution) given in their names,
    e.g. ``space-fsaverage_den-10k_hemi-lh_pial.surf.gii``.

    Parameters
    ----------
    fnames : list of str
        Names of the files

    Returns
    -------
    dict or list or str
        Files for each (space, density), where a group with only one file has
        its name instead of a list. If there is only one group, then only its
        files are returned.

    """
    groups = {}
    for fname in fnames:
        fields = dict(part.split('-', 1) for part in Path(fname).name.split('_') if '-' in part)
        key = (fields.get('space'), fields.get('den', fields.get('res')))
        groups.setdefault(key, []).append(fname)
    
    groups = {key: files if len(files) > 1 else files[0] for key, files in groups.items()}
    if len(groups) == 1:
        return next(iter(groups.values()))
    
    return groups

def get_data_dir(data_dir=None):
    """
    Get the folder for downloaded data, and create it if it does not exist.

    Parameters
    ----------
    data_dir : str, optional
        Folder to use. Default is the one named by the environment variable
        EIGEN_DATA or, without that, ``~/eigenstrapping-data``

    Returns
    -------
    str
        Path of the folder

    """
    if data_dir is None:
        data_dir = os.getenv('EIGEN_DATA', '~/eigenstrapping-data')
    folder = Path(data_dir).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    
    return str(folder)

def _match_files(info, *, den=None, res=None, tags=None, **fields):
    """
    Choose the files that have all of the requested properties.

    Parameters
    ----------
    info : list of dict
        Properties of each file
    den, res : str or list of str, optional
        Accepted densities and resolutions. A file has one or the other, so it
        is chosen if either is accepted.
    tags : str or list of str, optional
        Tags that a file must have, all of them if there are several
    fields : str or list of str
        Accepted values of any other property, e.g. ``hemi='lh'``. All files
        with that property are accepted if the value is 'all'.

    Returns
    -------
    list of dict
        Properties of the chosen files

    """
    sizes = [size for option in (den, res) if option is not None for size in _as_list(option)]
    fields = {key: value for key, value in fields.items() if value is not None}
    
    def is_wanted(entry):
        if sizes and 'all' not in sizes and (entry.get('den') or entry.get('res')) not in sizes:
            return False
        if tags is not None and tags != 'all':
            if not set(_as_list(tags)) <= set(_as_list(entry.get('tags') or [])):
                return False
        return all(
            entry.get(key) is not None and (value == 'all' or entry[key] in _as_list(value))
            for key, value in fields.items())
    
    return [entry for entry in info if is_wanted(entry)]

def get_dataset_info(name):
    """
    Get the properties of all files in a dataset.

    Parameters
    ----------
    name : str
        Name of the dataset, e.g. 'eigenmodes'

    Returns
    -------
    list of dict
        Properties of each file that can be downloaded, including its `url`

    """
    datasets = json.loads(FILE_LIST.read_text())
    if name not in datasets:
        raise KeyError(f'there is no dataset "{name}", the options are {sorted(datasets)}')
    
    files = [dict(entry, url=_file_url(entry['url'])) for entry in datasets[name]]
    
    return [entry for entry in files if entry['url'] is not None]
