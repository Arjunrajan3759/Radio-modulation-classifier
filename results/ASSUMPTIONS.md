# Phase 0

The verify-data command checks every array even with the global smoke flag.
T0.3 requires complete coverage, and the trusted pickle loads as a single dictionary.
The verifier reports dtype without imposing a conversion. Phase 1 owns conversion.

# Phase 1

Class indices follow the modulation list in SPECS.md, starting at zero.
Within each class, blocks follow ascending SNR and preserve source row order.
This makes the mapping independent of pickle dictionary order.

Smoke preparation takes the first 5% of each shuffled per-key partition
and compacts the retained rows under data/processed/smoke. This preserves
partition membership and keeps the full training scale separate.

# Phase 2

- Use the specified channel counts and raw float32 I/Q samples. Keep the
  Phase 1 loaders with four CPU threads, zero workers and batches of 256.
- Use Adam with the framework defaults except for a starting rate of 0.003.
  Construct the cosine schedule after timing the first epoch. The second
  epoch starts at the same rate, then the schedule decays towards 0.0001.
- Budget up to 20 minutes of estimated training and validation, capped at
  24 epochs. Divide the budget by the measured first epoch time and round
  down. Include validation in each timing and stop if any exceeds 10 minutes.
- Select the earliest epoch with the highest validation P. Evaluate test
  once after selection. Store accuracies as fractions. The +18 dB confusion
  matrix uses validation data, with true classes on rows.
- To avoid unpickling checkpoints, baseline.pt contains a NumPy archive of
  named tensors and BatchNorm buffers. Use radioproof.train.load_checkpoint.
  Store the original validation predictions alongside it for the reload test.
- Keep smoke outputs under artifacts/float/smoke so a short run cannot
  replace the full results or checkpoint.
