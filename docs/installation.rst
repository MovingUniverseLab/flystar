============
Installation
============

Install FlyStar from PyPI:

.. code-block:: bash

   pip install flystar

That pulls in the whole runtime set listed in ``pyproject.toml`` -- numpy,
scipy, astropy, matplotlib, tqdm and jplephem (which astropy needs for the JPL
ephemeris behind the Parallax model). Python 3.11 or newer.

To work on the code, install from the repository instead:

.. code-block:: bash

   git clone https://github.com/MovingUniverseLab/flystar.git
   cd flystar
   pip install -e .

Three further packages are imported lazily, inside the functions that use them,
so install them only if you want those features: ``shapely``
(polygon-restricted initial guesses via ``starlist_vertices``), ``astroquery``
(Gaia queries in :mod:`flystar.analysis`) and ``plotly`` (interactive plots in
:mod:`flystar.plots`). They are grouped as an extra:

.. code-block:: bash

   pip install 'flystar[optional]'      # or, from a checkout: pip install -e '.[optional]'

