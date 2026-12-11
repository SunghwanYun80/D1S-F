<!--
Developer: Sunghwan Yun
Institution: KAERI
-->

# D1S-F

D1S-F 1.0.1, based on OpenMC 0.15.3.

D1S-F extends the direct one-step method (D1S) to fission products and the
decay chains of reaction products. It provides shutdown dose rates from a
single coupled calculation of neutron and photon transport, including when
that calculation solves the neutron transport eigenvalue problem. The decay
photon source for each reaction is derived from activation branching ratios
or independent fission yields using the Bateman equations for the depletion
chain. Sampled photons are generated at neutron collision points, and, after
transport, the dose tally for each gamma line is scaled to each selected
cooling time.

This repository holds the source tree of OpenMC 0.15.3 with the D1S-F
additions and changes. Each of the CMake options `OPENMC_D1SF_METHOD_D` and
`OPENMC_D1SF_METHOD_F` turns on a part of the C++ additions of D1S-F; the build
below turns on both. `NOTICE.md` lists the OpenMC 0.15.3 files that D1S-F
changes and the OpenMC 0.15.3 files that this tree does not hold.

## Documentation

The D1S-F method and its use are described in two pages of the documentation
in this tree: `docs/source/methods/method_f.rst` (theory and implementation)
and `docs/source/usersguide/d1s_method_f.rst` (user guide).

The rest of the documentation is that of OpenMC 0.15.3. The OpenMC 0.15.3
documentation is published at https://docs.openmc.org/en/v0.15.3/.

## Building

The commands below follow the recorded build of this release, on Linux under
WSL 2 on a Windows host, with GCC 14.3.0, CMake 4.3.4, Open MPI 5.0.10,
parallel HDF5 2.1.0 and Python 3.12. `HDF5_PREFIX` is the installation prefix
of the parallel HDF5 library and `INSTALL_PREFIX` the directory to install
into; set both before running the commands.

```sh
git clone --branch D1S-F-V1.0.1 https://github.com/SunghwanYun80/D1S-F.git
cmake -G "Unix Makefiles" -S D1S-F -B build \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=gcc -DCMAKE_CXX_COMPILER=g++ \
    -DOPENMC_USE_MPI=ON -DOPENMC_USE_OPENMP=ON \
    -DOPENMC_D1SF_METHOD_D=ON -DOPENMC_D1SF_METHOD_F=ON -DOPENMC_BUILD_TESTS=ON \
    -DHDF5_PREFER_PARALLEL=ON -DHDF5_ROOT="$HDF5_PREFIX" \
    -DCMAKE_INSTALL_PREFIX="$INSTALL_PREFIX"
cmake --build build -j 32
cmake --install build
```

The Python package is then installed into a virtual environment in the
directory `VENV`:

```sh
python -m venv --system-site-packages "$VENV"
"$VENV/bin/python" -m pip install --no-deps --no-build-isolation --no-index -v ./D1S-F
```

The recorded machine had no network access: `--no-index` and `--no-deps` keep
pip from downloading anything, and the packages that the Python API and the
tests use came from the Python environment that the virtual environment sees
(`--system-site-packages`). setuptools, wheel and the Python packages that
OpenMC 0.15.3 requires must therefore already be installed in that
environment. The Python package keeps the name `openmc` of OpenMC. Its version
is `0.15.3+d1sf.1.0.1`, the OpenMC base version 0.15.3 and the D1S-F version
1.0.1.

## Running

The executable reports both versions:

```sh
export OMP_NUM_THREADS=16 OMP_STACKSIZE=512M
"$INSTALL_PREFIX/bin/openmc" --version
```

```text
OpenMC version 0.15.3
D1S-F version 1.0.1
Commit hash: <commit of the source tree>
```

The C++ library of this build performs a single coupled calculation of
neutron and photon transport, in which D1S-F generates decay photons at
neutron collision points. The calculation is started from a Python script, as
described in the user guide listed under Documentation: the script computes
the D1S-F tables, passes them to the library through its C API and runs the
transport in the same process with `openmc.lib`. The `openmc` executable has
no input for these tables and therefore generates no D1S-F photons. Every MPI
process runs the script. `CROSS_SECTIONS` is the `cross_sections.xml` file of
an OpenMC nuclear data library, `MODEL_DIR` the model directory and
`d1sf_run.py` a script written as in the user guide:

```sh
export OMP_NUM_THREADS=16 OMP_STACKSIZE=512M OPENMC_CROSS_SECTIONS="$CROSS_SECTIONS"
cd "$MODEL_DIR"
mpiexec -n 8 --bind-to none -x OMP_NUM_THREADS -x OMP_STACKSIZE -x OPENMC_CROSS_SECTIONS "$VENV/bin/python" d1sf_run.py
```

The header of the output names both versions and the parallel setting:

```text
         Version | 0.15.3
   D1S-F Version | 1.0.1
     Commit Hash | <commit of the source tree>
   MPI Processes | 8
  OpenMP Threads | 16
```

Set the number of MPI processes (`-n`) and of OpenMP threads
(`OMP_NUM_THREADS`) for your machine, and the same numbers in the script.

## Testing

With `-DOPENMC_BUILD_TESTS=ON`, the C++ tests run in the build directory:

```sh
cd build
ctest --output-on-failure
```

In the recorded run all 11 CTest targets passed, and so did the 39 Catch2
cases of their 10 test executables.

The D1S-F Python tests are in `tests/unit_tests`. Some of them read files that
are not distributed with this repository. Each such test reads the path from
an environment variable and is skipped, with a reason that names the variable,
when the variable is unset or names no file:

| Variable | What it names | Tests that read it |
|---|---|---|
| `D1SF_TEST_CHAIN_FILE` | a depletion chain file | 3 chain-step cases |
| `D1SF_TEST_CROSS_SECTIONS` | a `cross_sections.xml` file | the same 3 chain-step cases |
| `D1SF_DEPTH1_BASELINE_DIR` | a directory of earlier depth-1 results | 12 depth-1 reduction cases |
| `D1SF_TEST_NI58_REFERENCE_CSV` | the Ni-58 reference table | 4 Ni-58 table cases |
| `D1SF_FIXTURE_SOURCE_HASHES` | the file of SHA-256 values of the reference model builders | 10 fixture-adapter cases |
| `D1SF_RUN_E2E_TRANSPORT` | when set to `1`, the end-to-end transport case runs | 1 end-to-end case |

The 3 chain-step cases also need a build in the folder `build_d1sf_method_d`,
which the build above does not make. With none of the variables set, the 531
cases of the D1S-F Python tests and `tests/unit_tests/test_d1s.py` in the
recorded run gave 500 passed, 1 failed and 30 skipped. The failed case is
`tests/unit_tests/test_d1s.py::test_apply_time_correction` of OpenMC. It stops
in `openmc/tallies.py` (`get_pandas_dataframe`) with
`ValueError: setting an array element with a sequence` under pandas 3.0.3 of
the recorded environment, as it did with D1S-F 1.0.0.

## Citing

If you use D1S-F, please cite this release:

- Sunghwan Yun, *D1S-F 1.0.1, based on OpenMC 0.15.3*, Korea Atomic Energy
  Research Institute (KAERI), 2026. https://github.com/SunghwanYun80/D1S-F,
  tag `D1S-F-V1.0.1`.

Citation metadata is in `CITATION.cff`. D1S-F is based on OpenMC; please also
cite OpenMC:

- Paul K. Romano, Nicholas E. Horelik, Bryan R. Herman, Adam G. Nelson, Benoit
  Forget, and Kord Smith, "[OpenMC: A State-of-the-Art Monte Carlo Code for
  Research and Development](https://doi.org/10.1016/j.anucene.2014.07.048),"
  *Ann. Nucl. Energy*, **82**, 90–97 (2015).

## License

D1S-F is distributed under the MIT License, as OpenMC is. `LICENSE` holds the
license text with the copyright notice of OpenMC and a copyright line of KAERI.

## Contact

Sunghwan Yun, Korea Atomic Energy Research Institute (KAERI),
syun@kaeri.re.kr.
