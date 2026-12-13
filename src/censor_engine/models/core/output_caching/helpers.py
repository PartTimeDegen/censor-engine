import hashlib
import pickle
import zlib
from pathlib import Path

from censor_engine.models.libraries.ai_models.output_schemas import (
    DetectorOutput,
)


def file_sha256(path: Path | str, chunk: int = 1 << 20) -> str:
    sha = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            sha.update(block)
    return sha.hexdigest()


def encode_outputs(outputs: list[DetectorOutput]) -> bytes:
    payload = [o.model_dump(mode="python") for o in outputs]
    return zlib.compress(
        pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL), level=3
    )


def decode_outputs(blob: bytes) -> list[DetectorOutput]:
    payload = pickle.loads(zlib.decompress(blob))
    return [DetectorOutput.model_validate(d) for d in payload]
