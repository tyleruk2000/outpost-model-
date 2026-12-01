# Playback and Chat public guides

Root-authored documentation for the approved microscope brief, pending independent review.
Two new public chapters explain actual saved-state playback and one original Chat decision.
Each has two Mermaid process diagrams, evidence limits, explicit user actions, initial state
versus later weights and exact stdlib Terminal programme. New catalogue entries and exact
source allowlist additions make the links available offline. README and Learning path link
the new views; screenshots come only from authored disposable models in actual Chromium.

The seven examples added to guideAssets and six real-world chapters were reviewed separately
under real-world-docs-review.md, including the optional service lifecycle correction. This
package includes those allowlist additions because the shared file is root-owned.

## Real command proof

Both literal heredoc programmes ran sequentially against a disposable local server built
from /private/tmp/modellab-playback-teaching-candidate-g_vhxbd1, including the approved task11A
server source. The backend used by Chat is unchanged by the Chat UI task.

- Playback: /private/tmp/modellab-playback-final-guide-proof.json, run14b6aadfdb92,
  document SHA84134d4a6c9c8a4a86250437b762c32d83c9c8fdb8234b148205d778d66cc9e3.
  Actual0/12/24 inventory and first embedding-row window export15165bytes, exit0.
- Chat: /private/tmp/modellab-chat-final-guide-proof.json, run40000acf08ab,
  document SHAa623fc0d8930da3c6e4e617fa1e267219d8d3ea8723f158dcc600e311edd0c90.
  Eight-token maximum greedy request at actual24, original retained IDs and source revision
  checked on reconstructed observation, separated evidence export19933bytes, exit0.
- Command: python3 /private/tmp/modellab-verify-microscope-guide.py --root <above>
  --guide docs/<chapter>.md --prefix /private/tmp/modellab-<chapter>-final-guide.
  Helper extracts the public programme verbatim, starts and stops a separate practice lab,
  verifies data-folder identity and local mode, records exact source hashes, then removes
  only that temporary practice folder. No owner records or remote service used.

## Screenshots and review boundary

Playback four layout/theme images come from approved timeline correction2 Chromium evidence.
Chat four origin screenshots come from correction1 actual Chromium under
/private/tmp/modellab-microscope-chat-fix1-browser/. Root visually inspected the desktop dark
origin; it shows original piece2/ID58 and retained10/17 input, with7 excluded IDs. There are
no owner names or prompts. Exact identities stay in authored numerical proof artifacts.
The root guide manifest /private/tmp/modellab-playback-chat-guides.json hashes every owned
file. Diff is /private/tmp/modellab-playback-chat-guides.patch; product source review belongs
to the existing timeline and Chat task reviews. Combined doc/link/browser gates follow the
final integration freeze; this report does not claim a release or a finished retention UI.
