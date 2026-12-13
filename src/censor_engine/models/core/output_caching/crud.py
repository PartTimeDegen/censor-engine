from sqlalchemy import select
from sqlalchemy.dialects.sqlite import insert
from sqlalchemy.exc import IntegrityError

from censor_engine.models.libraries.ai_models.output_schemas import (
    DetectorOutput,
)

from .database import SessionLocal, init_db
from .helpers import decode_outputs, encode_outputs
from .models import Detection, Media

init_db()  # runs once, when crud is first imported

# Rows per INSERT. 4 bound variables per row, so 200 rows = 800 variables,
# safely under SQLite's limit even on old versions (999).
_CHUNK_SIZE = 200


# Media Hashing
def add_hash(sha: str) -> int:
    """Return the media id for this hash, creating the row if needed."""
    with SessionLocal() as session:
        media_id = session.scalar(select(Media.id).where(Media.sha256 == sha))
        if media_id is not None:
            return media_id

        media = Media(sha256=sha)
        session.add(media)
        try:
            session.commit()
        except IntegrityError:
            # Another process inserted the same hash first
            session.rollback()
            return session.execute(
                select(Media.id).where(Media.sha256 == sha)
            ).scalar_one()
        return media.id


def read_hash(sha: str) -> int | None:
    """Return the media id for this hash, or None if it isn't cached."""
    with SessionLocal() as session:
        return session.scalar(select(Media.id).where(Media.sha256 == sha))


# Detection Caching
def add_detection(
    media_id: int, model: str, frame: int, outputs: list[DetectorOutput]
) -> None:
    """Insert or overwrite the outputs for one frame."""
    with SessionLocal() as session:
        session.merge(
            Detection(
                media_id=media_id,
                model=model,
                frame=frame,
                data=encode_outputs(outputs),
            )
        )
        session.commit()


def read_detection(
    media_id: int, model: str, frame: int
) -> list[DetectorOutput] | None:
    """Return cached outputs, or None if this frame was never processed."""
    with SessionLocal() as session:
        blob = session.scalar(
            select(Detection.data).where(
                Detection.media_id == media_id,
                Detection.model == model,
                Detection.frame == frame,
            )
        )
        return None if blob is None else decode_outputs(blob)


def add_detections(
    media_id: int, model: str, frames: dict[int, list[DetectorOutput]]
) -> None:
    """Bulk insert or overwrite outputs for many frames in one transaction."""
    if not frames:
        return

    rows = [
        {
            "media_id": media_id,
            "model": model,
            "frame": frame,
            "data": encode_outputs(outputs),
        }
        for frame, outputs in frames.items()
    ]

    with SessionLocal() as session:
        for i in range(0, len(rows), _CHUNK_SIZE):
            stmt = insert(Detection).values(rows[i : i + _CHUNK_SIZE])
            stmt = stmt.on_conflict_do_update(
                index_elements=["media_id", "model", "frame"],
                set_={"data": stmt.excluded.data},
            )
            session.execute(stmt)
        session.commit()


def read_detections(
    media_id: int, model: str
) -> dict[int, list[DetectorOutput]]:
    """Return all cached frames for a media/model pair, keyed by frame."""
    with SessionLocal() as session:
        stmt = select(Detection.frame, Detection.data).where(
            Detection.media_id == media_id,
            Detection.model == model,
        )
        return {
            frame: decode_outputs(blob)
            for frame, blob in session.execute(stmt)
        }
