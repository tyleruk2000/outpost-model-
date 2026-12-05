# Exact native snapshot retirement protocol

The internal transaction is under review. Production activation will require the
separately reviewed proposal, continued-training proof, disk accounting, and
save-worker lifecycle. Opening Storage or starting a managed lab confers no
retirement authority.

The worker holds its run mutation guard first. The managed Host then obtains
exclusive independent-reader admission and the storage mutation lock. The
transaction checks the current limiting policy, exact authored snapshot,
current publication, protection generations, and actual local or named owner.
An unsettled local or named publication prevents retirement. The transaction
holds its guards through registry settlement and samples lease expiration again
immediately before moving or unlinking a saved file.

One local owner-wide intent names exactly one run and saved version, with its
physical catalogue, configuration, payload, and stage. This lets recovery find
a previous operation directly. The stage is a sibling of the saved-file
directories, so an archive scan cannot copy a disputed stage as saved history.
The active intent precedes canonical movement. A second durable receipt binds
the actual independently checked staged inode before it can be unlinked.
The local or named registry is settled for that version before the intent clears.

The filesystem must support durable directory writes and exclusive rename. The
lab verifies both on the staged payload's actual device. The service must own
the stage and its parent. The stage is mode 0700 and its parent denies group
and other writes. These checks include the held and rebound snapshot directory.
The directories and mutable files establishing retirement authority must have no extended ACL. Darwin checks the actual descriptor's extended ACL and
Linux checks access and default POSIX ACL attributes. Missing capability
results in refusal. The private namespace is an operating-system authority
boundary. A process with the service's credentials or administrator
access is outside this boundary.

The returned version accounts for the ctime change caused by moving a file.
A later owner without an already recorded staged version cannot prove that
change and preserves the staged bytes. A recorded operation can settle after
a crash only when the original current policy, authoring record, placement
and protections still permit it. A different Host may recognise the
earlier sealed intent only with a fresh empty protection registry. The
recorded in-process generation is checked within its original Host.
The operation cannot begin a fresh scan or retire another file. A failed check leaves the remaining files and records for
inspection.

Only disposable managed fixtures are used to test the transaction's mutation
and restart boundaries. The current release does not register a public
mutation or startup consumer for this internal transaction.
