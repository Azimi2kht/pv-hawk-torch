# Testing PV-Hawk-Torch

Install `requirements-dev.txt` in an isolated environment, then download the IR model with `python -m pvhawk_torch.download_weights --model ir`.

Run `python -m pytest tests/unit tests/integration/test_segmentation.py` from the repository root. The migration tests explicitly require an environment **without** either legacy framework installed. They check every project Python file/notebook for legacy imports, crop sampling, real converted inference, and gradients for all five training losses.

Other pipeline integration tests are under `tests/integration`. Reconstruction/refinement require the full Docker image. Upstream fixture data is preserved unchanged. See `MIGRATION.md` for the three inherited cross-version/fixture mismatches; these tests are retained rather than silently replacing the expected data. CI names the supported regression subset explicitly, and the full container build can be dispatched manually.
