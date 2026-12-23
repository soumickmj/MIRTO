# Contributing

Bug reports and fixes are welcome.

- Open an issue with the command, the full output and the version (`mirto --version`). Do not attach scans, and
  remove names from paths.
- Install for development with `uv pip install -e ".[models,dev]"` (or the same with `pip`, or `poetry install --extras "models dev"`).
- Before a pull request, run `pytest -m "not gpu and not weights"` and `ruff check .`. The tests marked `gpu` and `weights` need a
  CUDA device and the downloaded files.
- Documentation: `uv pip install -r docs/requirements.txt && mkdocs build --strict`. Update `docs/cli-reference.md` when an option
  changes.
- Do not copy code of method authors into the repository; it is fetched at a pinned version (`src/mirto/data/upstream.json`).
- Contributions are accepted under the Apache-2.0 licence of the repository.
