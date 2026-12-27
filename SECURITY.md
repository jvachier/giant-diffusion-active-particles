# Security policy

## Supported versions

Only the latest state of the `main` branch is supported.

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private reporting instead: the **Security** tab of this repository, then
**Report a vulnerability**. Describe the problem, the affected file or command, and how to reproduce it.

You can expect a first answer within two weeks. Once a fix is available, the report is published with credit to you,
unless you prefer to stay anonymous.

## Scope

This is research code that runs locally: it has no server, takes no network input and handles no credentials. Relevant
reports are, for example:

- memory errors in the native programs (`simulation/`) caused by a crafted plan, command line or configuration file;
- a script that writes or deletes files outside the repository;
- a vulnerable dependency (`uv.lock`), or a weakness in the GitHub workflow.

Two things to know when you use files from others:

- A simulation plan names the output files to write. Read a plan before you run it.
- `--kernel` compiles and runs the given Metal source on the GPU. Use only sources that you trust.

A wrong number is not a security problem: please open a normal issue with the matching template.
