class CrispASRSetupError(RuntimeError):
    """CrispASR cannot run here, or a model cannot be made ready or opened: no film can be done."""


class CrispASRRunError(RuntimeError):
    """A CrispASR call failed."""
