# Configuration file for Sphinx documentation builder.

project = "MRLang"
copyright = "2025, MRLang Contributors"
author = "MRLang Contributors"
release = "0.1.0"

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.intersphinx",
    "nbsphinx",
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]

# Napoleon settings (Google/NumPy docstrings)
napoleon_google_docstring = False
napoleon_numpy_docstring = True

# nbsphinx settings
nbsphinx_execute = "never"

# Intersphinx mapping
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://pytorch.org/docs/stable", None),
}
