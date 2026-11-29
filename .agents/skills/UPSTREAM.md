# Repository skills

These development tools are checked in so Cloud and CLI sessions can read the same instructions, scripts and references from a fresh checkout. Updating a skill is an explicit change to the repository.

| Source | Upstream version | Copied directories | Licence |
| --- | --- | --- | --- |
| Superpowers | [7.0.2 · 22f0b463e7a5e579904dd6211a520321035526f7](https://github.com/obra/superpowers/tree/22f0b463e7a5e579904dd6211a520321035526f7/skills) | All 15 directories under `skills/` | [Upstream MIT licence](../licenses/superpowers-LICENSE) |
| Build Web Apps | [0.1.2 · 981b02c0c44058b595f3b4180002c3ae3c806d40](https://github.com/openai/plugins/tree/981b02c0c44058b595f3b4180002c3ae3c806d40/plugins/build-web-apps) | All six directories under `plugins/build-web-apps/skills/` | MIT, as declared in the [upstream manifest](../licenses/build-web-apps.plugin.json). [Licence text](../licenses/build-web-apps-MIT.txt) |

The Build Web Apps distribution at this revision declares MIT in its manifest and supplies no separate licence file in the bundle or at the repository root. The copy includes the original manifest and preserves the author information in each skill.

Additional notices for the third-party skills come from the authors' repositories.

| Skill author | Licence record | Source |
| --- | --- | --- |
| shadcn | [MIT notice](../licenses/shadcn-ui-MIT.md) | [shadcn-ui/ui](https://github.com/shadcn-ui/ui/blob/0e5b2e621a9ee4cf6a604bbe6c5c0d5b70561eb4/LICENSE.md) |
| Stripe | [MIT notice](../licenses/stripe-ai-MIT.txt) | [stripe/ai](https://github.com/stripe/ai/blob/538dae7cc6bd38d28cd98291d637445ea2a4779d/LICENSE) |
| Supabase | [MIT notice](../licenses/supabase-agent-skills-MIT.txt) | [supabase/agent-skills](https://github.com/supabase/agent-skills/blob/c9be0e931b7930f7d02126d04774d904c381e7d7/LICENSE) |
| Vercel Engineering | React skill metadata declares MIT. That revision supplies no separate licence file. | [vercel-labs/agent-skills](https://github.com/vercel-labs/agent-skills/blob/5a37a6329fbad3666c3207392a6a7c0110e92efb/skills/react-best-practices/SKILL.md) |

To update, inspect the new upstream revisions, copy the complete skill directories with their file modes, compare them to those revisions and update this table and the licence records together. Native Codex skill names come from each `SKILL.md` header. The `shadcn-best-practices` directory declares `shadcn` and `supabase-best-practices` declares `supabase-postgres-best-practices`.
