MRLang Documentation
====================

**MRLang** is a domain-specific language for MRI reconstruction, embedded in
both Python and MATLAB.  The core is built on the PyTorch C++ frontend
(libtorch), with Python and MATLAB bindings for interoperability.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   getting_started
   api/index
   examples/index


Getting Started
---------------

Install the Python package in development mode::

   pip install torch --index-url https://download.pytorch.org/whl/cpu
   pip install -e ".[dev]"

Run the tests::

   pytest


Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
