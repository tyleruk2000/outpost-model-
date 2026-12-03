"""Pure queue status projection; no native code, inference or artifact publication."""
from .chat_results import checked_envelope,checked_comparison


def comparison_status(envelope):
    """Available saved evidence may describe incomplete or failed operations."""
    value=checked_envelope(envelope);result=checked_comparison(value['comparison'])
    failures=value['evidence']['failures']
    if not isinstance(failures,dict) or set(failures)!={'base','tuned'} or any(
        failure not in (None,'timeout','stopped','unavailable') for failure in failures.values()):
        raise ValueError('comparison operational failure inventory')
    for arm in ('base','tuned'):
        if failures[arm] is not None:
            return 'incomplete',f'The {arm} arm ended {failures[arm]}; inspect the retained observations.'
    if any(getattr(case,arm).status!='complete' for case in result.cases for arm in ('base','tuned')):
        return 'incomplete','At least one reply did not complete; inspect the retained observations.'
    return 'complete',None
