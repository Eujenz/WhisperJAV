"""One speech model opened through CrispASR's Python package."""

import math
import os
from pathlib import Path

import numpy as np

from whisperjav.crispasr import native_log
from whisperjav.crispasr.errors import CrispASRRunError, CrispASRSetupError

SAMPLE_RATE = 16000
LANGUAGE = "ja"
# No model is given less: a shorter piece can stop the process inside CrispASR.
SHORTEST_SAMPLES = math.ceil(0.2 * SAMPLE_RATE)


class BindingEngine:
    def __init__(self, model_path: Path, backend: str, use_gpu: bool, label: str):
        self.model_path, self.backend, self.use_gpu, self.label = Path(model_path), backend, use_gpu, label
        self._session = None

    def open(self) -> None:
        try:
            import crispasr
        except ImportError as e:
            raise CrispASRSetupError(f"CrispASR could not be loaded on this computer: {e}") from e
        native_log.quiet_debug_lines(crispasr)
        try:
            session = crispasr.Session(str(self.model_path), n_threads=max(1, min(8, os.cpu_count() or 4)),
                                       use_gpu=self.use_gpu)
        except OSError as e:
            raise CrispASRSetupError(f"CrispASR could not be loaded on this computer: {e}") from e
        except RuntimeError as e:
            raise CrispASRSetupError(f"The model {self.label} could not be opened ({self.model_path}): {e}") from e
        found = getattr(session, "backend", "")
        if found != self.backend:
            session.close()
            raise CrispASRSetupError(f"The model {self.label} could not be opened ({self.model_path}): "
                                     f"CrispASR read it as '{found}', not '{self.backend}'")
        self._session = session

    def transcribe(self, audio: np.ndarray) -> str:
        """The text of a piece of 16 kHz mono float32 audio."""
        if self._session is None:
            raise CrispASRRunError("the CrispASR model is not open")
        if len(audio) < SHORTEST_SAMPLES:
            return ""
        try:
            segments = self._session.transcribe(audio, sample_rate=SAMPLE_RATE, language=LANGUAGE)
        except (RuntimeError, ValueError) as e:
            raise CrispASRRunError(str(e)) from e
        return "".join(str(segment.text or "") for segment in segments)

    def close(self) -> None:
        session, self._session = self._session, None
        if session is not None:
            session.close()
