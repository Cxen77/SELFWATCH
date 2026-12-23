"""Saved portal sessions: rolling live recordings, storage listing and clearing."""
from collections import deque
import json
from pathlib import Path
import re
import shutil
import time
import zlib

SESSION = re.compile(r"studio-[a-f0-9]{16}")
RETAIN_MINUTES = (0, 5, 10, 30)
MIN_FREE_BYTES = 2*1024**3
TRACK_FIELDS = ("instance_index", "camera_id", "stream_epoch", "local_id", "global_id", "hits", "status",
                "protection_state", "visual_suppressed", "identity_status", "association_method", "coordinate_space")
MEMORY_FIELDS = ("local_id", "global_id", "observed", "state", "age_s")


def _rounded(value, digits):
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, (list, tuple)):
        return [_rounded(v, digits) for v in value]
    return value


def slim(record):
    """What playback needs. Continuous sessions do not keep research diagnostics."""
    return dict(frame=record["frame"], observation_id=record["observation_id"], image=record["image"],
        model=record["model"], task=record["task"], keypoint_schema=record["keypoint_schema"],
        instances=[dict(p, score=round(p["score"], 3), box_xyxy=_rounded(p["box_xyxy"], 1),
                        mask_polygon_xy=_rounded(p["mask_polygon_xy"], 0),
                        keypoints_xyc=_rounded(p["keypoints_xyc"], 2)) for p in record["instances"]],
        tracks=[dict({k: t[k] for k in TRACK_FIELDS if k in t}, candidates=[],
                     trajectory=_rounded(t["trajectory"][-8:], 1)) for t in record["tracks"]],
        identity_memory=[{k: m[k] for k in MEMORY_FIELDS if k in m} for m in record["identity_memory"]],
        appearance_diagnostics=[], identity_audit={}, timings={})


class Recording:
    """Frames of one session. With retain_s, only the newest stretch is kept."""

    def __init__(self, output, store, retain_s=None):
        self.output, self.store, self.retain_s = Path(output), store, retain_s
        self.frames, self.count = deque(), 0
        self.stuck, self.pruned_at = [], None

    def next_image(self):
        return f"images/{self.count:06d}.jpg"

    def append(self, record):
        self.count += 1
        if not self.retain_s:
            self.frames.append(record)
            return
        now = record["frame"]["captured_at_s"]
        payload = zlib.compress(json.dumps(slim(record), allow_nan=False, separators=(",", ":")).encode(), 1)
        self.frames.append((now, record["image"], payload))
        while self.frames and self.frames[0][0] < now-self.retain_s:
            self.stuck.append(self.frames.popleft()[1])
        waiting, self.stuck = self.stuck, []
        for name in waiting:
            try:
                (self.output/name).unlink(missing_ok=True)
            except OSError:  # Windows: a viewer still has the picture open
                self.stuck.append(name)
        if self.pruned_at is None or now-self.pruned_at >= 5:
            self.pruned_at = now
            self.store.prune(now-self.retain_s)

    def write_review(self, data):
        """Stream data.json so a long recording is never expanded in memory."""
        head = json.dumps(dict(data, frames=[]), allow_nan=False)
        before, after = head.rsplit('"frames": []', 1)
        with (self.output/"data.json").open("w", encoding="utf-8") as out:
            out.write(before+'"frames": [')
            for number, item in enumerate(self.frames):
                text = zlib.decompress(item[2]).decode() if self.retain_s else json.dumps(item, allow_nan=False)
                out.write((", " if number else "")+text)
            out.write("]"+after)


def low_disk(path):
    return shutil.disk_usage(path).free < MIN_FREE_BYTES


def cited_sessions(root):
    """Sessions named by project documents or result summaries are evidence."""
    root, found = Path(root), set()
    for folder, patterns in ((root, ("*.md",)), (root/"docs", ("*.md", "*.json")), (root/"research", ("**/*.md",)), (root/"runs", ("*.json",))):
        for pattern in patterns:
            for path in folder.glob(pattern):
                found.update(SESSION.findall(path.read_text(encoding="utf-8", errors="ignore")))
    return found


def _size(path):
    total = 0
    for item in path.rglob("*"):
        try:
            total += item.stat().st_size if item.is_file() else 0
        except OSError:  # a live recording may have just dropped this file
            continue
    return total


def list_sessions(root, active=None):
    cited, rows = cited_sessions(root), []
    for path in (Path(root)/"runs").iterdir():
        if not SESSION.fullmatch(path.name) or not path.is_dir():
            continue
        rows.append(dict(id=path.name, bytes=_size(path), saved_at=path.stat().st_mtime,
                         reviewable=(path/"data.json").is_file(),
                         locked="In use" if path.name == active else "Cited in research" if path.name in cited else None))
    return sorted(rows, key=lambda r: -r["saved_at"])


def clear_sessions(root, identifiers, active=None):
    """Permanently delete exactly the named sessions; refuse the whole request if any is locked."""
    if (not isinstance(identifiers, list) or not 1 <= len(identifiers) <= 1000
            or any(not isinstance(i, str) or not SESSION.fullmatch(i) for i in identifiers)):
        raise ValueError("Choose saved sessions to delete")
    available = {row["id"]: row for row in list_sessions(root, active)}
    chosen = sorted(set(identifiers))
    for identifier in chosen:
        if identifier not in available:
            raise ValueError("A chosen session no longer exists. Refresh the list.")
        if available[identifier]["locked"]:
            raise ValueError(f"{identifier} is locked: {available[identifier]['locked'].lower()}")
    runs, deleted, failed = (Path(root)/"runs").resolve(), [], []
    for identifier in chosen:
        path = runs/identifier
        if path.resolve() != path:  # a link could point outside the project
            failed.append(identifier)
            continue
        for attempt in range(3):
            try:
                shutil.rmtree(path)
                deleted.append(identifier)
                break
            except OSError:
                time.sleep(.1)
        else:
            failed.append(identifier)
    return dict(deleted=deleted, failed=failed, freed_bytes=sum(available[i]["bytes"] for i in deleted))
