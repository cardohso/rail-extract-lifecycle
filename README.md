# rail-extract-lifecycle

A model lifecycle for the extraction models in
[rail-extract-lora](https://github.com/cardohso/rail-extract-lora): register, evaluate, promote and
roll back, with git as the source of truth and MLflow as a view rebuilt from it.

**Status: in progress.** Only the project skeleton exists so far. The design is in
[docs/DESIGN.md](docs/DESIGN.md).

Setup needs [uv](https://docs.astral.sh/uv/): run `make setup`, then `make test`.
