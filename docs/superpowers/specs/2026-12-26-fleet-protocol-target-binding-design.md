# Fleet protocol 2: a signed request names the machine it is for

Ticket `lab-o2c`. Written and built on 26 December 2026 by a builder agent; the owner
approved a new fleet protocol version for it. Statements about the lab are read from
`main` at `f1ab4991`. It changes the section "The signature" of the
[fleet design](2026-12-20-fleet-of-machines-design.md), which stays as written for
protocol 1; where the two differ, this one is the normative text for protocol 2. None of
the fleet's files is named in a `runtime/*/source-hashes.json`, so no source lock is
touched.

## What is signed today (protocol 1)

A request's signature (`protocol.request_text`) covers ten fields: the label
`modellab-fleet-request`, the protocol `1`, the method, the `Host` header as sent, the
raw path, the raw query, the time, the nonce, the control lab's identity and the body's
SHA-256. An answer's signature (`protocol.answer_text`) covers eight: the label
`modellab-fleet-answer`, `1`, the machine's identity, the controller id from the request,
the request's nonce, the request's signature, the status and the body's SHA-256.

## The gap

Nothing in the request text says which machine the request is for. The `Host` header is
signed, but it names an address, not a machine: two machines can be reached by the same
name and port (an SSH tunnel's `127.0.0.1:18421` to one machine today and to another
tomorrow, a router handing an address to a different computer, the same `MODELLAB_HOSTS`
name on two machines). So a request signed for machine A, recorded on the way, is accepted
by machine B if B holds the same key, as long as B accepts that `Host` and the request's
time is within 300 seconds of B's clock. B's nonce memory has never seen it. Two
machines hold the same key when a person copies one `fleet-key` to a second computer, or
copies a whole data folder (then the identity is copied too; see below).

The answers do not have this gap: an answer's signature covers the machine's identity and
the request's nonce and signature, and the control lab checks the identity against the one
it pinned.

The risk is low (ticket `lab-o2c`, P4): whoever holds the key can sign any request for
any machine that holds it. What binding adds is that someone who only *sees* the traffic,
without the key, cannot move a recorded request from one machine to another.

## The change: protocol 2

### The signed fields

The request text gains one field, after the controller: the **identity of the machine the
request is for** (32 lowercase hex), or the empty string for the one request that cannot
know it (below). Eleven fields, joined by `\n`, no trailing newline:

1. `modellab-fleet-request`
2. `2`
3. the method
4. the `Host` header as sent
5. the raw path
6. the raw query without `?`, or empty
7. the time header
8. the nonce header
9. the controller header
10. the target header: the machine's identity, or empty when the header is absent
11. the body header

The new request header is `X-Modellab-Fleet-Target`: `^[0-9a-f]{32}$`, at most once.
Every field still has an alphabet without `\n`, and the only field that may be empty
besides the query is the target, whose alphabet otherwise is exactly 32 hex characters, so
a joined text still splits back into its fields one way only.

The answer text keeps its eight fields; only field 2 becomes `2`. It already names the
machine, the controller and the request it answers.

### How the control lab learns the identity it binds to

It already has it. When a person adds a machine, the control lab sends one `hello`, checks
the signed answer and pins the identity it carries (`FleetClient`, `machines.add`). Every
later request to that machine is made by a client pinned to that identity
(`controller_routes.pinned`, `check_machine`), which now also signs it as the target.

The add's first `hello` is the only request sent before the identity is known. It is sent
**without** the target header, and its field 10 is empty. A machine accepts a request
without a target only for `POST hello`. That `hello` reads only and keeps nothing (its
route checks the control lab's name and drops it), and its answer is signed over that
request's nonce and signature, so moving it to another machine gains nothing but a signed
description that a key holder could ask for anyway.

### When the control lab's idea of the identity is stale or wrong

The person never types an identity; it is pinned from a signed answer. It is stale when a
different lab now answers at the address: its data folder was replaced, its
`fleet-machine-id` deleted, or the address now leads to another computer with the same key.

That machine verifies the signature (it holds the key), sees a target that is not its own,
and refuses with a **signed** `409 fleet_wrong_machine`, before it checks the time or
admits the nonce and before it reads any of the body. The answer carries its own identity,
so the control lab, finding a good signature from an identity other than the pinned one,
does what it does today: it records the identity that answered, sends nothing more to it,
and shows "Identity changed" with both identities. The person removes the machine and adds
it again if that is intended. No new state is needed on the screen.

A signed `fleet_wrong_machine` from the pinned identity itself would mean a fault in one of
the two labs; it is shown as any other refusal by the machine, with its own words.

A copied data folder copies the identity as well as the key: two machines made that way
are the same machine as far as the protocol can tell, and binding does not separate them.
The guide already says a copied data folder copies the identity.

### Verifying a request, in this order (protocol 2)

1. Header syntax, as in protocol 1, plus: the target header, if present, exactly once and
   32 hex. Failure: unsigned `401 fleet_signature`, or `413 fleet_too_large`.
2. Protocol header not `2`: unsigned `409 fleet_protocol_mismatch` with
   `machine_protocol: 2`.
3. Key id: unsigned `401 fleet_key_rejected`, counted.
4. Signature over the eleven-field text: unsigned `401 fleet_signature`, counted. From here
   every answer is signed.
5. **Target**: absent on anything but `POST hello`, or not this machine's identity:
   signed `409 fleet_wrong_machine`. Not counted by the failure limiter (only a key holder
   gets here) and the nonce is not admitted, so such requests cannot fill the nonce memory.
6. Time (`fleet_clock`), 7. nonce (`fleet_replay`, `fleet_busy`), 8. body
   (`fleet_body_mismatch`), 9. the route, as in protocol 1.

The target check comes before the protocol-1 checks that remain because a request for
another machine is refused whatever its time or nonce.

### Replay within the window

To the machine it was signed for: unchanged. The nonce memory refuses it
(`fleet_replay`); after a restart it is accepted once more until its time leaves the
window, and every operation is idempotent, as the guide's list of measured cases says.

To another machine holding the same key: refused `fleet_wrong_machine` (new), except the
add's unbound `hello`, which reads only.

### Streamed bodies

Unchanged. The body's SHA-256 is still a signed header; a streamed upload is still
counted and hashed as the route reads it and refused if it ends with another hash. Because
the target is checked at step 5, a request for another machine is refused before a byte of
its body is read.

### Both directions

The only requests are from a control lab to a machine; a machine never sends a request.
Requests gain the target. Answers were already bound to the machine (its identity), to the
control lab (the controller id) and to the one request (its nonce and signature); their
version field moves to `2` with the request's, so a protocol-1 answer never verifies as a
protocol-2 one.

### The version story

`FLEET_PROTOCOL` becomes `2`. The path prefix stays `/api/fleet/peer/v1/`: a protocol-1
machine refuses any other path at its step 1 as `fleet_signature`, which a control lab
shows as "Key refused", the wrong message. With the old prefix, a protocol-1 machine
reaches its step 2 and refuses with `fleet_protocol_mismatch`, which both versions already
show plainly. Equality stays exact: a lab sends only protocol 2 and refuses protocol 1;
there is no fallback, so nothing is ever silently signed the old way.

| Control lab | Machine | What happens | What the person sees |
|---|---|---|---|
| 2 | 1 | the machine refuses unsigned, `machine_protocol: 1` | card "Protocol differs": the address answered that it speaks fleet protocol 1 and this lab speaks 2; update the lab on that machine |
| 1 | 2 | the machine refuses unsigned, `machine_protocol: 2` | the old lab's own words: it speaks fleet protocol 2, this lab speaks 1; update the older lab |
| 2 | 2 | works | as before |

The control lab's words now say which lab to update when the numbers show it (this lab
or the lab on that machine), and the page no longer assumes protocol 1 when a stored state
lacks its numbers. The protocol-1 lab cannot be changed, so its words stay as they are;
they already name both numbers and say to update the older lab.

Nothing stored changes: keys, pinned identities, machine records, sent-run records and
fetched copies are read as before. A machine's card shows the protocol from its last good
`hello` until the next check. A run admitted from now on records `fleet_protocol: 2` in
its environment record; older records keep `1`.

### Updating two machines

Update every lab that takes part, in either order (`git pull`, then restart each lab;
a machine with `MODELLAB_FLEET_PEER=1` as before). Until both ends of a pair run protocol
2, every check, send and follow between them is refused with "Protocol differs"; nothing
is sent and nothing is lost. A run already sent keeps training on the machine, because it
is in the machine's own queue; its page on the control lab cannot fetch rows meanwhile and
fetches from where its copy stopped once both are updated. After updating, press Check on
each machine's card once.

## Tests (built test first)

- `test_fleet_protocol.py`: new test vectors for protocol 2 (a bound and an unbound
  request, and an answer), the eleven fields, the target's alphabet and the empty target.
- `test_fleet_peer_auth.py`: a request signed for machine A is refused by machine B that
  holds the same key (signed `fleet_wrong_machine`, B's identity, nonce not admitted, body
  not read); a request without a target is refused except `hello`; a replay to the right
  machine within the window is refused as a replay, as before; a protocol-1 request is
  refused with `machine_protocol: 2` and the message; a streamed upload to the right
  machine still hashes as read.
- `test_fleet_client*.py`: the client signs its pinned identity as the target, sends no
  target only on an add's first `hello`, and a machine with another identity answering a
  bound request is "Identity changed"; protocol-1 machines are a protocol mismatch naming
  which lab to update.
- Web: `fleetWords` words for an older and a newer machine, and the default number.
