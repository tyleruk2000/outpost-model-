# Task 30 independent review findings

Initial review requests changes. Original implementer fixes and reports covering tests; independent reviewers check the fix delta.

## lab-hny.31.1: Resolve shared storage selections only once

Important: storage.py:192 and locations.py:312 resolve again after confined_path. A shared folder changed between resolutions can redirect registration, including archive probe/marker writes. Open the approved canonical result directly with Folder.anchored; add deterministic race regression.

## lab-hny.31.2: Create download payload through pinned catalogue

Important: downloads/records.py:183 opens catalogue by descriptor but uses Folder.at(path, create=True) for FILES. A moved/disconnected catalogue can recreate parents or follow replacements outside allowed storage. Use pinned root.folder(FILES, create=True), retaining explicit existing symlink branch. Test disconnect/replacement.

## lab-hny.31.3: Keep startup folder policy immutable and fail closed

Important: config.py:153 already canonicalises roots; path_policy.py:15 resolves again, possibly authorising a changed tree. policies_for at line27 also re-resolves data directory, so changed link can return unrestricted empty policy. Bind exact startup root tuple and stable data key, fail closed on changed identity. Test requests and worker snapshots.

## lab-hny.31.4: Reject non-folder and invalid home root settings

Minor: config.py permits existing regular-file roots and expanduser outside error handling raises for unknown ~username; path_policy.py browse does likewise. Reject existing non-directories with bad_roots, preserve missing removable roots, map expansion failure to bad_roots/path_not_allowed. User requests actionable minor fixes too.

## lab-hny.31.5: Preserve keyboard focus through shared-folder navigation

Important: FolderPicker.tsx:26-33 removes focused Subfolder while uncached child loads and Up when returning root. Focus falls to body. Preserve or deliberately transfer focus; test actual sequential keyboard journey rather than programmatic focusing in e2e/network-mode.mjs:70-80.

## lab-hny.31.6: Show a usable API address for specific network binds

Important: SettingsScreen.tsx:112-114,142-145 claims same-machine Outpost uses loopback even with supported specific LAN-only MODELLAB_BIND. Derive usable address or avoid claim; clearly distinguish remote Bearer and local exemption. Guide line46 local names also misleading for LAN-only bind.

## lab-hny.31.7: Prevent stale folder submission after failed refresh

Important: FolderPicker.tsx:14-15,26-34 retains cached listing/path and readiness after refetch fails. Root -> descend -> disconnect -> Up/refetch leaves unavailable plus enabled Add source. Suppress stale selection/hidden path/readiness during pending/failed validation and surface API hint.

## lab-hny.31.8: Preserve exact selected filesystem names

Important: Sources.tsx:87-89 trims picker paths. Selecting /shared/stories with a trailing space when sibling without space exists silently sends the wrong folder. Preserve exact server-selected paths including registered relative path; trim only manually typed text. Regression must distinguish siblings.

## lab-hny.31.9: Wait for server mode before mode-dependent controls

Important: Sources.tsx:22-24,55-58,141-146 and SettingsScreen.tsx:110-137 treat pending/failed system query as local. After sign-in this shows unrestricted fields/loopback URL; failed system query leads /v1/models without Bearer and sign-in loop. Render loading/error until mode known, avoid wrong-mode requests.

## lab-hny.31.10: Verify dataset ready state and actual text in network journey

Important evidence gap: guide step5/harness83-84 stop at named row, which appears for building/failed jobs too. Open row, await ready state and assert actual fixture preview; update guide to The start of the text. Report only measured evidence. Clarify guide remote Bearer distinction.

## lab-hny.31.11: Clean network browser fixtures when server spawn fails

Minor: e2e/network-mode.mjs spawn error can reject before cleanup when the server executable is missing. Handle spawn failure and always remove the owned temporary directory. Reviewer also suggests focused closed-SSE-401 recovery coverage where missing.

Review classification correction: .31.10 is minor (evidence and guide gap), rather than an application security issue. All eleven are accepted for correction under the owner's request to finish actionable findings.

## lab-hny.31.12: Isolate folder policy validation between data stores

Important regression found during server fix round 1: identity validation ran for
all configured stores before selecting the requested binding. The reviewer
reproduced a healthy store refusing after another store moved. Round 2 selects
by recorded stable aliases first. Independent re-review accepts the correction;
focused tests include requests, worker snapshots, retained root restrictions and
loss of the original alias plus canonical-directory replacement.

Server review status: .31.1–.4 and .31.12 addressed; fix round 2 approved with no
new breakage. Full gates still pending; web findings are separately in progress.

Web fix round 1 approved: .31.5–.11 addressed, no new defects in the delta.
The reviewer checked the implementation and reported real-browser evidence;
no duplicate test run was made while the full server gate was running.

## lab-hny.31.13: Reset confirmation focus race

The full local browser gate found one failure (11 other journeys passed).
Unchanged repeats reproduced it twice in eight runs. A Chromium trace showed the
animation-frame focus callback ran before the confirmation input mounted. The
bounded fix focuses on mount and restores the preview button after its enabled
state commits; timing-controlled tests cover open, cancel and refused removal.
The unchanged browser journey then passed eight of eight. Independent web
re-review approved the delta with no new breakage. Exact confirmation and
single-request deletion guards remain intact. Full web/local browser gates rerun.
