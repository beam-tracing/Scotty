Scotty
======

Scotty is a beam-tracing code for Doppler backscattering (DBS) synthetic
diagnostics in tokamaks. It launches a Gaussian beam, traces it through the
plasma, and computes where along the beam the signal comes from and how
strong it is: the filter functions of the beam model of DBS
[[1]](https://doi.org/10.1088/1361-6587/ac57a1).


Status
------

- **v4 is the stable version.** The latest release is 4.0.1, on the `master`
  branch. It has the beam model of v3, with cylindrical (R, ζ, Z) or Cartesian
  (X, Y, Z) coordinates (`geometry="cylindrical"` or `"cartesian"`), and it
  gives its outputs in both. It has been checked against v3 on the test suite
  and on DIII-D, MAST-U and MAST cases. A few features of v3 are not in v4
  yet, such as the filter-function widths and the GUI: the release notes list
  them, under "Removed" in 4.0.0.dev0. Please report problems on the
  [issue tracker](https://github.com/beam-tracing/Scotty/issues).
- **v3** (latest release 3.2.0) works in cylindrical coordinates only. Use it
  to reproduce work done with v3; see "Moving from v3 to v4" below.

Check which version you have with `scotty.__version__`. An install from
`master` after a release gives a development version such as
`4.0.2.dev5+g1234abc` (from `setuptools_scm`). In a git checkout it names the
commit that runs, as `4.0.2.dev0+g1234abc56789`, with `.dirty` at the end if
tracked files have changed since that commit.


Install
-------

The package is called `scotty-beam-tracing`, and the Python module is called
`scotty`. Scotty needs Python 3.10 or newer.

- v4, from PyPI:

  ```
  pip install scotty-beam-tracing
  ```

- v3, from PyPI:

  ```
  pip install "scotty-beam-tracing<4"
  ```

- v4, the latest development version, from GitHub:

  ```
  pip install git+https://github.com/beam-tracing/Scotty
  ```

- To develop Scotty, from a local clone:

  ```
  pip install -e ".[tests]"
  ```


Quick start (v4)
----------------

```python
from scotty import beam_me_up, get_parameters_for_Scotty

# A DBS beam in an analytical field with circular flux surfaces
kwargs = get_parameters_for_Scotty("DBS_synthetic")
dt = beam_me_up(**kwargs)  # also saved as scotty_output.h5
print(dt["diagnostics/dbs"]["filterfun_all"])
```

More examples are in
[`Examples/`](https://github.com/beam-tracing/Scotty/tree/master/Examples).


Moving from v3 to v4
--------------------

- A v3 script runs with `beam_me_up(**scotty.compat.from_v3_kwargs(kwargs))`.
  It converts v3's arguments and logs each change.
- Five arguments that v3 defaulted, or did not have, must now be given:
  `geometry` (`"cylindrical"` for v3's coordinates), `launch_flag` (it
  replaces v3's `vacuumLaunch_flag` and `vacuum_propagation_flag`),
  `Psi_BC_flag`, `find_B_method` and `density_fit_method` (and
  `temperature_fit_method` in a relativistic run). `from_v3_kwargs` fills in
  any that a v3 script leaves out and logs each choice. It uses v3's
  defaults, with two exceptions, so a converted script can give results
  different from v3's:
  - a vacuum launch (v3's default) that leaves `vacuum_propagation_flag`
    unset gets `launch_flag="vacuum_analytic"`, not v3's numerical
    propagation, which is not converged across the kink in the density at
    the plasma edge;
  - `launch_flag="vacuum_analytic"` with `Psi_BC_flag` unset gets
    `Psi_BC_flag="continuous"`, not v3's `None`, which assumes that the
    density is flat at the plasma edge.
- The data files are given by their paths (`magnetic_data_path`,
  `ne_data_path`, `Te_data_path`). EFIT and saved UDA files are read with the
  field constructors in `scotty.geometry`, and the field is given to
  `beam_me_up` as `find_B_method`.
- The output has the groups `inputs`, `solver`, `beam` and `diagnostics/dbs`.
  `scotty.compat.convert_output_file` converts output files between the two
  versions.
- The [release notes](https://scotty.readthedocs.io/en/stable/release_notes.html)
  list every change, and say which ones change results.


Documentation
-------------

https://scotty.readthedocs.io/: the inputs, the output, the layout of the code,
the API and the release notes.


Contribute
----------

- Source code: https://github.com/beam-tracing/Scotty
- Issue tracker: https://github.com/beam-tracing/Scotty/issues
- Run the tests with `pytest`, and format the code with `black` (CI checks
  both). Open pull requests against `master`.


Get help
--------

Open an issue on the [issue tracker](https://github.com/beam-tracing/Scotty/issues).


Cite
----

If you use Scotty in published work, cite
[[1]](https://doi.org/10.1088/1361-6587/ac57a1). It describes the beam model,
and its Appendix A derives beam tracing.

[1]
Hall-Chen, V. H., Parra, F. I., & Hillesheim, J. C. (2022).
[Beam model of Doppler backscattering](https://doi.org/10.1088/1361-6587/ac57a1).
*Plasma Physics and Controlled Fusion*, **64**(9), 095002.


License
-------

Scotty is licensed under the GNU General Public License, version 3
([`LICENSE.md`](https://github.com/beam-tracing/Scotty/blob/master/LICENSE.md)).
