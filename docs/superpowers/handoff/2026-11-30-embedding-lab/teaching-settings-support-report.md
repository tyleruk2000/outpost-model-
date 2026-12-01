# Settings, Downloads and Storage teaching closeout

## Coverage

| Screen | Existing coverage | Verified addition |
| --- | --- | --- |
| Settings | Test message, model list, Outpost setup and reset preview described their own actions. | Model-name help explains that `lab-<run id>` uses the latest saved step. It contrasts the compatible `role`/`content` request with the in-app Chat format and explicit step. Access advice follows actual local, token-protected network or opt-out status. Unknown network access keeps the address and switch hidden and offers retry. |
| Downloads and tasks | Overview, plan and detail reported actual queue, counts, speeds, file checks and destinations. | Download slots and the shared cap have field descriptions. Task and transfer help explain the queue, file checks, resume validators and when a dataset can still be building. The browser walked the exact guide links. |
| Storage | Local disk, named locations, archive and run rows reported actual paths and file sizes. | Local disk help explains the catalogue filesystem, the selected heavy-file location and where to read working memory. Its guide shows which stored bytes include archived payload. |

## Terminal evidence

The three shell blocks were extracted verbatim from the published Markdown and executed from the checkout root against the fresh loopback-only practice lab. The existing public lifecycle made dataset `8e226b833735`, Character tokeniser `4b747f44f650` and model run `dc13e846d670` with actual saved steps 0, 12 and 24.

- The compatible client selected the returned `lab-dc13e846d670`. The original reply contained seven spaces and reported `length`, 28 prompt tokens, 8 completion tokens and 36 total. It restored the switch to false. A subsequent `GET /v1/models` returned HTTP 403 with `api_switched_off`.
- The queue exercise returned empty status and task lists, two configured transfer slots, zero active/waiting/paused/attention counts and no measured speed or finish estimate. The literal resume-test command separately passed on the existing deterministic local fixture.
- On the storage exercise the connected `local` location matched the practice root, with 77,388,595,200 free bytes and 494,384,795,648 total bytes at that reading. Stored run, dataset and tokeniser sizes were 3,186,909, 66,845 and 721 bytes. The location had no benchmark. No storage changes were requested.
- All three blocks refused an intentionally different temporary root. The practice server shut down cleanly after Ctrl-C. See `cli/verified-fields.json` and the individual logs.

## Browser evidence

The Browser plugin was unavailable, so the repository's installed Playwright Chromium ran against the frozen production build and fresh local data. The four feature screens and guide destinations passed at 1440 and 390 px in light and dark themes. Keyboard Enter opened each help panel. Tab reached the guide link. Escape closed the panel and returned focus. The guide focused the linked heading and the terminal code opened by keyboard. The Settings draft and selection, unchecked private-model consent, unsaved transfer controls and archive path draft survived opening and closing help. The runs recorded no writes or external requests, and no framework overlay, console errors, page errors or horizontal overflow. All three local test servers shut down.

The download fixture used the existing test transport with DNS refused. The interrupted download resumed at `bytes=60000-` with `If-Range: "v1"`, received 150,000 bytes and passed its size check. A byte-for-byte comparison and SHA-256 matched the file moved into its actual ready dataset. This fixture supplied no published checksum, so its computed hash and published-checksum status remain separate. Browser runs opened the completed transfer and optional empty task board. The browser fixture also registered a real separate temporary storage folder and trained a real model on invented private text. Its Settings preview required the usual acknowledgement. Token-protected and opt-out wording were exercised with real server settings, each listener restricted to loopback. Unit cases separately cover loading, errors, missing flags and the guarded preview. Remote peers, speed benchmarks, archives, resets and public network fetching were outside this exercise.

## Checks

- Web regression red run recorded seven failures. The final focused run passed 56 tests across four files. Typecheck and frozen production build passed.
- The focused server run passed 62 cases covering guide links, compatible API behavior and the deterministic resume test. Frozen guide checks passed 21 cases. The published standalone resume command passed one case.
- The before snapshots and frozen after files are in `before/` and `freeze/`. Applying `change.patch` to the before snapshots recreated all 13 exact post-edit hashes. Patch SHA-256 is `484375b87f5cf158c5f792a31d6d462c1bbf8f3f72e49a2b578c272fd58ddd71`.
