"""Load subject metadata and slide paths from local dataset configuration."""

import json
from pathlib import Path
import re


def load_dataset_config(project_root, config_path=None):
    """Return public metadata, private slide paths, and the preview subject.

    Preserve configuration order so population subsampling remains reproducible.
    Filenames and legacy IDs are never included in the returned metadata.
    """
    root = Path(project_root)
    path = Path(config_path) if config_path else root / "dataset/dataset.local.json"
    if not path.is_file():
        raise FileNotFoundError(
            "Local dataset configuration missing. Create dataset/dataset.local.json "
            "using dataset/dataset.example.json as the format guide."
        )
    document = json.loads(path.read_text())
    subjects = document["subjects"]
    if not isinstance(subjects, list) or not subjects:
        raise ValueError("Dataset configuration must contain a nonempty subjects list.")
    metadata, slides = {}, {}
    for record in subjects:
        sid, filename = record["subject_id"], record["slide_filename"]
        if not re.fullmatch(r"subject_[0-9]{3,}", sid) or sid in metadata:
            raise ValueError("Use unique subject IDs such as subject_001.")
        if not filename or Path(filename).name != filename or "\\" in filename:
            raise ValueError("Slide filenames must be basenames inside dataset/raw_wsis.")
        if record["category"] not in {"ND", "LD", "BD", "HD", "VHD"}:
            raise ValueError(f"Invalid drinking category for {sid}.")
        slide_path = root / "dataset/raw_wsis" / filename
        if slide_path in slides.values():
            raise ValueError("Each slide must belong to exactly one subject.")
        metadata[sid] = {key: record[key] for key in ("category", "cohort", "sex")}
        slides[sid] = slide_path
    preview_subject = document.get("preview_subject", next(iter(metadata)))
    if preview_subject not in metadata:
        raise ValueError("The preview subject must appear in the dataset configuration.")
    return metadata, slides, preview_subject
