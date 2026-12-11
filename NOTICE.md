<!--
Developer: Sunghwan Yun
Institution: KAERI
-->

# NOTICE

D1S-F 1.0.1, based on OpenMC 0.15.3.

## License

This source tree is derived from OpenMC 0.15.3. OpenMC is distributed under the MIT
License. The license text is in `LICENSE`. It keeps the license text and the copyright
notice of OpenMC 0.15.3 unchanged and adds a copyright line of KAERI.

## D1S-F

D1S-F is developed by Sunghwan Yun at KAERI (Korea Atomic Energy Research Institute).
This covers the files that D1S-F adds to the OpenMC 0.15.3 source tree and the D1S-F
changes to the following 39 OpenMC 0.15.3 files:

- `.git_archival.txt`
- `.github/ISSUE_TEMPLATE/bug_report.md`
- `CITATION.cff`
- `CMakeLists.txt`
- `LICENSE`
- `MANIFEST.in`
- `README.md`
- `cmake/Modules/GetVersionFromGit.cmake`
- `docs/source/conf.py`
- `docs/source/devguide/docker.rst`
- `docs/source/devguide/workflow.rst`
- `docs/source/methods/index.rst`
- `docs/source/usersguide/index.rst`
- `include/openmc/capi.h`
- `include/openmc/chain.h`
- `include/openmc/particle_data.h`
- `include/openmc/reaction_product.h`
- `include/openmc/tallies/filter.h`
- `include/openmc/version.h.in`
- `man/man1/openmc.1`
- `openmc/__init__.py`
- `openmc/deplete/__init__.py`
- `openmc/deplete/d1s.py`
- `openmc/filter.py`
- `openmc/lib/core.py`
- `openmc/lib/filter.py`
- `pyproject.toml`
- `src/bremsstrahlung.cpp`
- `src/chain.cpp`
- `src/finalize.cpp`
- `src/initialize.cpp`
- `src/output.cpp`
- `src/particle.cpp`
- `src/photon.cpp`
- `src/physics.cpp`
- `src/reaction.cpp`
- `src/reaction_product.cpp`
- `src/tallies/filter.cpp`
- `tests/cpp_unit_tests/CMakeLists.txt`

## Tag

The tag `D1S-F-V1.0.1` marks this release.

## OpenMC 0.15.3 files not present in this tree

The following 30 files of the OpenMC 0.15.3 source tree are not present in this tree:

- `.github/ISSUE_TEMPLATE/config.yml`
- `.github/pull_request_template.md`
- `.github/workflows/ci.yml`
- `.github/workflows/dockerhub-publish-dagmc-libmesh.yml`
- `.github/workflows/dockerhub-publish-dagmc.yml`
- `.github/workflows/dockerhub-publish-dev.yml`
- `.github/workflows/dockerhub-publish-develop-dagmc-libmesh.yml`
- `.github/workflows/dockerhub-publish-develop-dagmc.yml`
- `.github/workflows/dockerhub-publish-develop-libmesh.yml`
- `.github/workflows/dockerhub-publish-libmesh.yml`
- `.github/workflows/dockerhub-publish-release-dagmc-libmesh.yml`
- `.github/workflows/dockerhub-publish-release-dagmc.yml`
- `.github/workflows/dockerhub-publish-release-libmesh.yml`
- `.github/workflows/dockerhub-publish-release.yml`
- `.github/workflows/dockerhub-publish.yml`
- `.github/workflows/format-check.yml`
- `CODEOWNERS`
- `CODE_OF_CONDUCT.md`
- `CONTRIBUTING.md`
- `Dockerfile`
- `examples/custom_source/build_xml.py`
- `examples/lattice/hexagonal/build_xml.py`
- `examples/lattice/nested/build_xml.py`
- `examples/lattice/simple/build_xml.py`
- `examples/parameterized_custom_source/build_xml.py`
- `examples/pincell/build_xml.py`
- `examples/pincell_multigroup/build_xml.py`
- `examples/pincell_random_ray/build_xml.py`
- `tests/regression_tests/mg_temperature/build_2g.py`
- `vendor/Catch2/fuzzing/build_fuzzers.sh`
