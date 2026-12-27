from dataclasses import dataclass


@dataclass(frozen=True)
class ModelFile:
    name: str
    label: str           # plain words for messages, with the file's quantization in brackets
    backend: str         # the model family CrispASR reports when it opens the file
    repo_id: str
    filename: str
    revision: str        # the pinned commit
    size: int            # bytes
    sha256: str
    licence: str
