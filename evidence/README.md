# Published evidence scope

This directory keeps compact benchmark summaries and test counts needed to audit the reported result. Public datasets, per-utterance ASR output, trial scores, embeddings, private audio, voiceprints and machine logs are intentionally excluded.

For privacy and portability, absolute paths in retained JSON summaries are replaced with `${PROJECT_ROOT}` or `${DATASET_ROOT}` placeholders. Numeric metrics, model hashes, protocol sizes and failure counts are unchanged. Historical narrative reports are preserved under `reports/` as dated phase snapshots and may mention the original Windows test workspace.
