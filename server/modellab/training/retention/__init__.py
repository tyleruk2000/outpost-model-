"""Checkpoint retention: which saved steps of a run to keep, and removing the others on request.

One step per module. `plan` decides what a policy keeps from the saved-file facts;
`preview` reads those facts and `preview_routes` serves the routes; `check` and
`continuation` prove that the newest full save can carry on training, in the child
process `continuation_worker`; `confirmation`, `policy` and `apply` take one confirmed
removal through; `retire` and `staging` remove one saved file through a recorded intent;
`publication`, `sources`, `browser` and `eligibility` say which saves the lab wrote, which
are in use and which may go. Removal works only in a data folder enrolled through
`modellab.catalogue`. Until lab-hhq.22 these were `modellab.training.retention_*` and
`checkpoint_retention` (now `plan`); `retention_continue` is now `continuation`.
"""
