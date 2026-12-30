"""Sphinx settings for the eigenstrapping documentation."""
import os
import sys

sys.path[:0] = [os.path.abspath('..'), os.path.abspath('.')]

project = 'eigenstrapping'
author = 'Systems Neuroscience Group Newcastle'
copyright = '2023, eigenstrapping devs'
release = '0.0.2'
language = 'en'
master_doc = 'index'

extensions = ['sphinx.ext.' + name for name in (
    'autodoc', 'autosummary', 'doctest', 'intersphinx', 'mathjax', 'napoleon', 'viewcode')]
extensions.append('sphinx_gallery.gen_gallery')

# API pages
autoclass_content = 'class'
autodoc_default_options = {'inherited-members': True, 'members': True}
autosummary_generate = True
numpydoc_show_class_members = False
intersphinx_mapping = {
    name: (url, None) for name, url in {
        'python': 'https://docs.python.org/3',
        'numpy': 'https://numpy.org/doc/stable',
        'scipy': 'https://docs.scipy.org/doc/scipy',
        'matplotlib': 'https://matplotlib.org/stable',
    }.items()}

# Example gallery
sphinx_gallery_conf = {
    'backreferences_dir': 'generated/modules',
    'doc_module': 'eigenstrapping',
    'ignore_pattern': r'/wip.*\.py',
    'reference_url': {'eigenstrapping': None},
    'thumbnail_size': (250, 250),
}

# Appearance
html_theme = 'sphinx_rtd_theme'
html_css_files = ['theme_overrides.css']
html_show_sourcelink = False
html_static_path = ['_static']
htmlhelp_basename = 'eigenstrappingdoc'
pygments_style = 'sphinx'
templates_path = ['_templates']
exclude_patterns = ['.DS_Store', 'Thumbs.db', '_build']
