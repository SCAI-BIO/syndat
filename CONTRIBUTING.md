# Contributing to Syndat

Thanks for improving Syndat. This page covers setup, the checks CI runs, and how to get a change merged.

## Setup

Python 3.10 to 3.13, [uv](https://docs.astral.sh/uv/) for dependencies, [nox](https://nox.thea.codes/) for the test matrix:

```bash
git clone https://github.com/SCAI-BIO/syndat.git
cd syndat
uv sync --frozen --group dev
```

## Tests and linting

```bash
uv run pytest                          # test suite
uv run pytest --cov=syndat --cov-branch  # with coverage
nox -s tests                           # full 3.10-3.13 matrix

# hard gate: syntax errors, undefined names, unused imports
uv run flake8 syndat tests examples --select=E9,F63,F7,F82
# advisory: complexity <= 10, line length <= 127
uv run flake8 syndat tests examples --exit-zero --max-complexity=10 --max-line-length=127
```

CI reports patch coverage to Codecov, so new behaviour needs tests.

## Documentation

```bash
uv run --with-requirements docs/requirements.txt sphinx-build -b html docs docs/_build/html
```

`make -C docs html` is equivalent when `sphinx-build` is on your `PATH`. The API reference is generated from docstrings (autodoc + napoleon), so use `:param:` and `:return:` fields.

## Layout and conventions

Code lives in `syndat/` (`syndat/rct/` holds clinical trial helpers), tests in `tests/test_<area>.py`, Sphinx sources in `docs/` with one page per public module under `docs/api/`, and runnable examples in `examples/`.

A new public module also needs an export in `syndat/__init__.py` (including `__all__`), a page in `docs/api/` copied from an existing one and listed in `docs/api/index.rst`, and tests.

## Issues and pull requests

- Search existing issues first; bug reports should include `syndat.__version__`, the Python version, and a minimal reproduction.
- Keep pull requests focused on one change.
- Reference the issue: `Closes #123` when the PR resolves it, `Part of #123` when it is one step of a larger issue.
- Do not bump the version; releases are cut from `main`.
- Never paste patient data, identifiers, or other sensitive data into issues, pull requests, or fixtures.
- Report security vulnerabilities privately as described in [SECURITY.md](SECURITY.md), not in a public issue.

## Credits

Authorship and contributions are recorded in [`CITATION.cff`](https://github.com/SCAI-BIO/syndat/blob/main/CITATION.cff) and in the [Zenodo metadata](https://doi.org/10.5281/zenodo.15791976).

Substantial work on a feature or the codebase is credited there. If you want to be included, email tim.adams@scai.fraunhofer.de with your name, affiliation, and ORCID.
