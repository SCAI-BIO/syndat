# Security Policy

## Supported versions

Security fixes are released for the latest version on [PyPI](https://pypi.org/project/syndat/). Older versions are not patched, so please upgrade before reporting.

## Reporting a vulnerability

Please do not open a public issue for a security problem.

Report it privately through [GitHub Security Advisories](https://github.com/SCAI-BIO/syndat/security/advisories/new) or by email to tim.adams@scai.fraunhofer.de. Include the affected version (`python -c "import syndat; print(syndat.__version__)"`), a description of the issue, and a minimal reproduction if you have one.

## Scope

Syndat runs locally: it processes the DataFrames you pass in and does not upload data or call remote services. Relevant reports include unsafe deserialisation, code execution through data or model inputs, and dependency vulnerabilities that affect the installed package.
