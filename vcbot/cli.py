"""Console entry point for ``vcbot``.

Argument handling happens first and the application module is imported after,
so ``vcbot --help`` and argument errors never pay for the Discord, Opus and
Whisper imports - and a broken CUDA install cannot stop them from working.
"""

import sys

from . import config


def main(argv=None):
    """Parse the command line, validate the model choice, then run the bot."""
    parser = config.argument_parser()
    token, config.settings = config.parse_startup(parser, argv)
    if config.settings.interactive or config.settings.tui:
        if not all(stream and stream.isatty() for stream in (sys.stdin, sys.stdout)):
            flag = "--tui" if config.settings.tui else "--interactive"
            parser.error(f"{flag} requires a terminal for standard input and output")

    from .main import run
    from .whisper_backend import available_models

    models = available_models()
    if config.settings.whisper_model not in models:
        parser.error(f"--whisper-model must be one of: {', '.join(models)}")
    return run(token)
