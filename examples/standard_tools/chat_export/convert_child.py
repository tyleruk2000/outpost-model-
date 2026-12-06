"""Run llama.cpp's convert_hf_to_gguf.py from the pinned checkout, in this process.

Started by convert.py as ``python -I -B convert_child.py <llama.cpp> <model> <out.gguf> <outtype>``.
``-I`` ignores PYTHONPATH and the user's site folder, so the checkout's own ``gguf-py``
and ``conversion`` folders are put on the path here, explicitly, and nothing else.

One change of behaviour, and only where the converter would fail on an import it
does not use: ``TextModel._create_vocab_sentencepiece`` imports ``sentencepiece``
first and only then checks for a ``tokenizer.model`` file; when there is none it
raises FileNotFoundError, and the Qwen converter then reads the byte-pair
tokeniser (``tokenizer.json``) instead. Qwen3 has no ``tokenizer.model``, and the
examples environment has no sentencepiece (the owner approved one download only).
So the method is replaced by one that does the file check first and raises the
same FileNotFoundError; if the file exists it stops with an error instead of
guessing. Nothing else in the converter is changed.
"""
import runpy
import sys
from pathlib import Path


def _no_sentencepiece(self):
    """The converter's file check, without the import it does not need here."""
    path = Path(self.dir_model) / 'tokenizer.model'
    if not path.is_file():
        raise FileNotFoundError(f'File not found: {path}')
    raise RuntimeError('this model has a tokenizer.model file, which needs sentencepiece (not installed)')


def main(argv):
    """Put the checkout on the path, replace the one method and run the converter."""
    llama, model, out, outtype = (Path(argv[1]), Path(argv[2]), Path(argv[3]), argv[4])
    sys.path[:0] = [str(llama / 'gguf-py'), str(llama)]
    from conversion import base
    base.TextModel._create_vocab_sentencepiece = _no_sentencepiece
    sys.argv = ['convert_hf_to_gguf.py', str(model), '--outtype', outtype, '--outfile', str(out)]
    runpy.run_path(str(llama / 'convert_hf_to_gguf.py'), run_name='__main__')


if __name__ == '__main__':
    main(sys.argv)
