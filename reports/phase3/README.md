# Interrupted evaluation — no full benchmark results

The six-checkpoint comparison was interrupted before the first checkpoint completed.
The partial progress log has been removed; it contained timing/progress only, no
completed AP scores. environment.json, protocol.json and original_file_hashes.json
are preserved as historical setup metadata. Their paths describe the layout before
the checkpoints and notebooks moved into models/ and notebooks/archive/.

There is no completed comparison, selected winner, or test-set result here.
Do not resume the full GPU evaluation on this laptop. The separate
../phase3_smoke/smoke_result.json is an eight-image compatibility check of the
original checkpoint, not a six-model benchmark. See ../../docs/RESULTS.md.
