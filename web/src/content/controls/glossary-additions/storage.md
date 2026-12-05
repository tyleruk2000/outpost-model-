### Checkpoint retention policy (retention policy, save_total_limit)

A rule for which saved checkpoints of a training run to keep and which to delete, so
the saves do not fill the disk. Hugging Face's `Trainer` has one as
`save_total_limit`: "Maximum number of checkpoints to keep. Deletes older checkpoints
in `output_dir`." The lab's preview limits the total bytes instead of the number of
files, keeps the newest saves first, and only proposes: it deletes nothing. Source:
Hugging Face Transformers documentation, Trainer, TrainingArguments
(https://huggingface.co/docs/transformers/main_classes/trainer); the lab's side is
`server/modellab/training/checkpoint_retention.py`.
