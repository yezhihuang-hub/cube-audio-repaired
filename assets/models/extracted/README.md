# Model root

The Git repository contains only `MODEL_MANIFEST.json`. Run `setup-models.ps1` on Windows or `setup-models.sh` on Linux to download the exact full-precision model bundle from this repository's `models-fp32-v1` GitHub Release.

After installation, run:

```text
python scripts/verify_models.py
```

Do not disable strict hashes or replace `model.onnx`/ERes2Net-Large while continuing to cite the published CER, RTF or EER values. Model sources and licenses are documented in `docs/handoff/MODEL_SOURCES.md` and `THIRD_PARTY_LICENSES/`.
