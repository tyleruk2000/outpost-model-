# Local ZIP dataset import

Owner approved the small standalone ZIP import described in chat: upload, preview/select pages, explain skipped attachments, use existing dataset preparation. This authorises this subset of lab-djc.3; live Notion synchronisation and broader versioned-corpus work remain deferred.

Approach: reuse ordinary uploads and the bounded ZIP reader already used for books. A preview lists relative paths, declared sizes and skip reasons. A selected import produces ordinary uploads with recorded archive/path provenance. No archive path becomes an extraction destination. This avoids a second dataset pipeline and preserves existing cleaning, splitting and source ordering. Reading a folder manually remains available; automatic recursive nested-ZIP extraction is out of scope.

Use current ZIP bounds (50 MB compressed, 2,048 entries, 1 MiB directory, 16 MiB/member, 64 MiB expanded and 200:1 ratio), checking actual decompressed bytes and checksums. Refuse unsafe names, duplicate entries, links, encryption and unsupported compression. Skip hidden system files, nested ZIPs and unsupported attachments visibly. CSV uses the existing explicitly selected text column; do not silently invent a table-to-prose conversion. No external requests. Import errors clean up newly created uploads; source archive remains available for retry. Preview does not imply content decoding has succeeded.

UI: Upload files accepts ZIP; each archive has a bounded, scrollable file table with checkboxes, select/clear controls, selected count, skip reasons and explicit Add selected files. Ordinary files retain Add source. Empty, loading and error states are explicit. Explain that importing prepares examples and does not train, and that Notion exports are snapshots. Record provenance in saved dataset source metadata. Settings already has preview-and-confirm deletion; verify it without deleting owner data.

Implementation choices: work in the current owner-authorised main checkout, preserve the unrelated existing draft/audit, and use explicit commit paths. No dependency changes. Tests use disposable data only. Final independent review and repository gates precede release.
