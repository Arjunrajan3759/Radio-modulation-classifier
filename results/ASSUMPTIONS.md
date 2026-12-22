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

# Phase 3

- Generated Lean files set `maxRecDepth` and `maxHeartbeats` using
  `set_option ... in` or at the top of each generated file only. Never
  set these globally in the lakefile or lean-toolchain.
- Every generated Proofs file ends with `#print axioms` for each final theorem.

# Phase 4

- Promote the original checkpoint parameters to float64 before folding BN
  and calibrating hidden scales to reduce floating-point cancellation.
  T4.1 compares both graphs in this precision on the same seeded sample.
  T4.4 uses the unchanged float32 validation metrics from Phase 2.
- Use the Phase 1 training input scale. Calibrate hidden scales using
  the 99.99th percentile after each hidden block divided by 127. Take
  up to 8192 seeded, shuffled training examples to limit calibration
  memory and reduce sensitivity to extreme activation outliers.
- Use max absolute weight divided by 127 for each folded tensor.
  Round to nearest with ties to even for inputs, weights, biases and
  multiplier selection. Choose the largest allowed shift giving a
  positive INT32 multiplier for the ratio of bias scale to output scale.
  Hidden requantization uses the specified offset and integer floor.
- Record completed accumulator maxima separately from maxima over
  all prefixes including the bias. The final dense layer returns logits
  directly and therefore has no multiplier or shift.
- Draw the validation folding probe and test vectors without replacement
  from their respective partitions with seed 1337. This avoids taking a
  contiguous block from the class-ordered splits. Layer outputs include
  pooling for convolution blocks and raw logits for the last layer.

# Phase 5

- Generate the baseline module with `python -m radioproof.cli export-lean`.
  Keep named neuron lists grouped by layer and convert them to indexed
  arrays once for inference. The runner uses the compiled model.
- Emit one JSON object per input with logits and argmax. Include each
  layer output for the first 50 vectors. The runner's `--smoke` flag
  limits it to those 50 inputs, 5% of the full vector suite.
- T5.3 uses `--mutate` to increment one final dense weight in memory.
  This isolates the effect on a single logit and preserves the files.

# Phase 6

- Theorems quantify over equal-length lists of weights and inputs and
  every natural prefix length. Length zero includes the bias. Taking
  beyond the fan-in gives the full sum. Convolution padding is covered
  because zero belongs to both input boxes.
- The generated proofs import the Phase 5 neuron lists and use the
  multipliers from the same Lean network. The Python export remains
  trusted. The proof concerns arithmetic in the stated boxes and does
  not establish equivalence of the executable to the mathematical model.
- Build both the library and executable by default so plain `lake build`
  checks the certificates. Measure a fresh copy without Lake caches.
- For T6.9, deliberately corrupt one zero coefficient beyond the INT8
  range in a separate Lean definition and an in-memory Python copy.
  This is a rejection test for the width checker, not an exportable model.

# Phase 7

- Rank each layer independently by the L1 norm of each output's current
  weights. Use stable sorting for ties and preserve the original order
  of retained units. Slice the classifier's input columns only. All
  eleven output classes participate in fine-tuning.
- Compare the masked and rebuilt graphs before fine-tuning on the same
  seeded 1024 validation examples. Use float64 copies to isolate indexing
  errors from float32 reduction order. Train and score in float32.
- Use the Phase 2 batch size and a fresh Adam optimizer per attempt.
  Schedule the cosine decay per update from 0.001 to 0.0001. For a retry,
  restore the pre-fine-tuning pruned weights and training shuffle state.
  Ten epochs replace the three-epoch attempt. Log both validation scores.
- Count each architecture once, using the final attempt's checkpoint
  and metrics. Include the baseline and the terminal rejected point.
  Freeze selection before reporting test metrics for each checkpoint.
  Smoke mode uses the isolated smaller dataset and a single one-epoch step.
- MACs per input count every convolution kernel coefficient at every
  pre-pooling position (including padded positions) and every dense weight.
  Count trainable parameters including biases and BN affine parameters.

## Phase 8

- Include the rejected terminal checkpoint for comparison. Keep the Phase 7
  selection and float validation and test scores frozen. Report INT8 validation
  separately so quantization cannot change the pruning decision.
- Measure signed extrema over every MAC prefix, including the initial bias,
  across the validation set. Use the smallest signed width containing both
  extrema to account for the asymmetric limits of two's complement.
- Use three CPU threads for integer validation and aggregate batches in order.
  Build each model and its layer proofs in an isolated copy with fresh Lake
  output to measure the full per-model budget and preserve baseline imports.
  Smoke runs use separate artifacts and do not contribute to the results.

## Phase 9

- A fresh local Git clone supplies the tracked project. Apply pending source
  and README changes there because the user reserves commits for manual review.
  Use a new virtual environment and the same trusted local dataset via a hard
  link. No weights, processed data or Lake caches are copied.
- The smoke commands cover the operational pipeline. Data inspection still
  checks the complete input before sampling. The synthetic scaling study is a
  design decision with saved evidence checked in the full suite. Smoke builds
  exercise the approved kernel checker on the baseline and one pruning step.
- Treat the opening sentence and the numbered project description as the
  existing claims section. Map training and pruning to C1, integer conversion
  and execution to C2, and safety and widths to C3 and C4. Freeze the wording
  of identifiers and list labels and compare measurements to the phase JSON.
- T9.4 runs outside pytest to avoid invoking the suite recursively. The
  in-suite smoke check binds the fresh-clone report to the README commands
  and source files with normalized line endings across Windows checkouts.
