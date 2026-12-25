"""Record children of active contract tests without affecting their stderr."""

import os


def _start():
    import atexit
    import sys

    from reader_audit import Recorder

    recorder = Recorder(os.environ["RFX_READER_ROOT"], os.environ["RFX_READER_DIR"])
    recorder.current = os.environ["RFX_READER_TEST"]
    recorder.reads[recorder.current] = set()

    def finish():
        try:
            recorder.current = None
            recorder.dump()
        except Exception:
            pass

    atexit.register(finish)
    sys.addaudithook(recorder.hook)


if os.environ.get("RFX_READER_TEST") and os.environ.get("RFX_READER_DIR"):
    try:
        _start()
    except Exception:
        pass
