# Probability precision correction independent review

Accepted narrow four-file delta against root 9242174. Exact reviewed diff archived at /private/tmp/gpt2-probability-reviewed.patch, SHA256 f02303ee905acb5dfa83e5b408c44295cf75476785a0a83e56bcc20efea5dba9. No actionable findings.

Prompt probability calculation promotes measured float32 logits to float64 for softmax and rounds once to float32 for the existing little-endian vector. This preserves the distribution definition and avoids accumulating normalisation error in float32. It does not renormalise an already rounded vector, relax the 1e-6 mass bound, change held-back loss arithmetic, alter top-token selection, or modify training/restore semantics. Existing finite/range/dtype/size/output mass validation remains byte-for-byte unchanged. Documentation accurately limits the precision statement to the probability calculation.

Independent pinned-interpreter comparison module: 32 passed in 5.51s, including real measure entry point with fake model and 50,257 actual numerical scores. Author RED log confirms the new regression failed at probability_bytes under the previous arithmetic. Additional independent 20-seed float32 score test: six old softmax vectors exceeded the unchanged mass bound; every corrected output passed and matched independently computed scalar exp/math.fsum probabilities exactly after one float32 cast. Maximum corrected mass error 3.1593572202837095e-10. These are bounded numerical tests, not full model jobs.

All 40 source manifest entries independently match their files; membership unchanged, only comparison.py digest changed to 71bd6c870a9d80b3f8dc467e77159efd5354b20d9fd62500138fa51cce106890. No root edits by reviewer.

Round 7 actual stderr establishes Invalid bounded probability vector at this validator, but the raw vector was not retained. FP32 roundoff is a demonstrated valid-input failure mechanism and a likely explanation for that run, not a measured historical vector diagnosis. This acceptance does not establish successful actual standard comparison or the 40-step scenario; a new source-bound actual run remains necessary.
