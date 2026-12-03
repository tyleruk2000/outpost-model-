# Independent search-only ancestor fix review

Accepted exact three-file patch `2d6685a89515e083992f17359e2965fb02667b82be24766b48d6bd08f0976ec0`, no actionable findings. execution.pySHA7694a038164263cbbc2b2b96976deb2d9671b7c3883abcf9857b6ab7af22ff3f. All owned hashes and complete38member source union verified; unchanged member set, actualbytes all match, canonical source5429ab5867e9ffceb311cf97c3d2f22e3317f3d01f09895db36848c0a97350a7. Policy and entire supervision.py (including seatbelt_profile) byte-identical to baseline. Root applycheck passed.

Only four ancestor directory opens in checked_file change to O_SEARCH|O_DIRECTORY|O_NOFOLLOW where available. Leaf O_RDONLY|O_NOFOLLOW|O_NONBLOCK, plain single-link file requirement, stamps/size/hash and held-final-reopened ancestor inode checks remain unchanged. No guard read/write roots, network rule or host support expansion. Parent JobDirectory/output write opens untouched.

Independent15nonguarded tests passed, then16full tests passed0.07s through explicitly authorised harmless sandbox-exec optional interpreter regression outside enclosing sandbox. This exercises exact candidate helper under unchanged production profile, allowed leaf, directory-list refusal and outside-read refusal; symlink/rebound/leaf tests pass.

Additional independent exact-helper production-profile probe `/private/tmp/review_gpt2_search_guard.py` successfully read one authored allowed file. All9held ancestor descriptor listings refused; unrelated authored file read and write refused; loopback socket connection refused; unrelated bytes remained unchanged. Child exit0 confirmed/reaped. Evidence `/private/tmp/gpt2-search-independent-guard.json`. No model imports/allocations, training, full-size job or owner data involved.

Accepted as a narrow guard-compatible traversal correction, not model/runtime acceptance. Prior source26b9 failed tiny admission remains distinct failure evidence; new5429source requires fresh actual app/model proof. No root edits by reviewer.
