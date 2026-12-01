# Optional access-token requirement

The owner explicitly requested and confirmed disabling the access-token gate
for this home deployment, retaining protection by default elsewhere.

Add MODELLAB_REQUIRE_ACCESS_TOKEN=0|1, default1, captured at startup in Network.
Malformed values fail closed with a configuration error. In network mode,0
skips credential creation/loading and authentication, while retaining trusted
host/origin, shared folder binding/path rules, reset/private acknowledgements
and existing route settings. Anyone who can reach this deployment can use it.
Local-only mode keeps its existing behaviour. No secret is deleted or printed
when disabled; re-enabling reuses the existing checked token.

Access middleware must still verify its configured data-folder binding when
authentication is off. POST/api/access returns an explicit no-token-needed
result without cookie in that mode. System status reports whether a token is
required. Startup and docs accurately describe the chosen mode. Deploy only
reviewed committed changes, with the owner's environment flag0; rollback
keeps the last working version if startup or health fails.

Verification: default remote401; explicit off remote API and enabled v1 access;
bad Host/Origin rejected; storage binding and reset gate remain; invalid flag
refused; no token file created/read when off; existing token reused after on.
Independent review, focused access/host/start tests, normal gates and local/LAN
read-only probes after deployment.
