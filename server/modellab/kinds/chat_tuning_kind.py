"""Fixed authored Qwen lesson, with no generic model-reader capability."""
from modellab.errors import LabError
from modellab.tuning import chat_lesson_contract as c


def dedicated_reader_required():
    return LabError('ability_unavailable', 'This run uses the dedicated chat fine-tuning lesson reader.',
                    'Open its exact saved step in Chat fine-tuning.', status=409)


class ChatTuningKind:
    id = 'chat_tuning'
    name = 'Chat fine-tuning'
    capabilities = []
    abilities = []
    explore_panels = []

    def settings(self):
        return {'presets': {}, 'fields': [], 'lesson_url': '/train/chat-tuning'}

    def validate(self, config, train_tokens, val_tokens):
        from modellab.tuning.chat_run import recorded_inputs
        recorded_inputs(config)

    def disk_estimate(self, config, vocab_size=None):
        return {'checkpoints': 5, 'checkpoint_bytes': 5 * c.STAGE_LIMITS['checkpoint_bytes']}

    def load(self, *args, **kwargs):
        raise dedicated_reader_required()

    def train(self, ctx):
        from modellab.tuning.chat_run import drive
        drive(ctx)
