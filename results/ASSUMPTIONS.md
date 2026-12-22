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
