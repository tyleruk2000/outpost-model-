"""Owned GPT-2 descendants use only the dedicated guarded product lifecycle."""
from modellab.errors import LabError


def dedicated_reader_required():
    return LabError('ability_unavailable','This descendant uses checked saved-state comparisons.',
                    'Open Local GPT-2 fine-tuning for this run.',status=409)


class Gpt2Kind:
    id = 'gpt2_lora'
    name = 'Local GPT-2 adapter'
    capabilities = []
    abilities = []
    explore_panels = []

    def settings(self):
        return {'presets':{},'fields':[],'lesson_url':'/train/fine-tune?origin=local'}

    def validate(self, config, train_tokens, val_tokens):
        from modellab.fine_tuning.gpt2_training import recorded_inputs
        recorded_inputs(config)

    def disk_estimate(self, config, vocab_size=None):
        from modellab.fine_tuning.gpt2_training import recorded_inputs
        from modellab.fine_tuning.gpt2_checkpoint import MAX_CHECKPOINT
        count=recorded_inputs(config).identity['goal']+1
        return {'checkpoints':count,'checkpoint_bytes':count*MAX_CHECKPOINT}

    def load(self, *args, **kwargs):
        raise dedicated_reader_required()

    def train(self, ctx):
        from modellab.fine_tuning.gpt2_training import drive_gpt2
        execution = ctx._restored_gpt2
        if execution is None:
            execution = ctx.gpt2_service.open_training(ctx.run,ctx.gpt2_lease,ctx.resume_step)
        ctx._restored_gpt2 = execution
        try:
            drive_gpt2(ctx,execution)
        finally:
            execution.close()
