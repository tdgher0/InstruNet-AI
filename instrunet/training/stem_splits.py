"""Deterministic song splits and SDXDB23 archive identity."""

from hashlib import sha256
import json
import random


def fingerprint_tracks(tracks):
    fingerprint = sha256()
    for song, stems in sorted(tracks.items()):
        for stem, info in sorted(stems.items()):
            fingerprint.update(f"{song}/{stem}:{info.CRC:08x}\n".encode())
    return fingerprint.hexdigest()


def recorded_splits(tracks, archive_fingerprint, report, maximum):
    if report.get("archive_member_fingerprint") != archive_fingerprint:
        raise ValueError("The dataset archive does not match the recorded split.")
    if report.get("windows_per_song_cap") != maximum:
        raise ValueError("Use the recorded --windows value when restoring a split.")
    splits = report.get("splits")
    if not isinstance(splits, dict) or set(splits) != {"train", "validation", "test"}:
        raise ValueError("The split report must contain train, validation, and test song lists.")
    seen = set()
    for ids in splits.values():
        if not isinstance(ids, list) or not ids or any(not isinstance(song, str) for song in ids):
            raise ValueError("Each recorded split must contain a non-empty list of song IDs.")
        selected = set(ids)
        if len(selected) != len(ids) or seen & selected or not selected <= tracks.keys():
            raise ValueError("Recorded song splits must be disjoint and exist in the archive.")
        seen.update(selected)
    return splits


def split_songs(tracks, song_limit, archive_fingerprint, provenance, maximum,
                reserved_full_tracks, reference_id):
    reserved_ids = set()
    ids = sorted(tracks)
    random.Random(42).shuffle(ids)
    ids = ids[:song_limit]
    if len(ids) < 6:
        raise ValueError("Expected at least six songs in the archive.")
    holdout = max(1, round(len(ids) * 0.15))
    splits = {"train": ids[2 * holdout:], "validation": ids[:holdout], "test": ids[holdout:2 * holdout]}
    if provenance is not None:
        if provenance["archive_member_fingerprint"] != archive_fingerprint:
            raise ValueError("Baseline comparison requires the same dataset archive.")
        old_splits = provenance["splits"]
        exposed = set(old_splits["train"]) | set(old_splits["validation"])
        if reserved_full_tracks is not None:
            if provenance["windows_per_song_cap"] != maximum:
                raise ValueError("The shared test split requires the baseline's --windows value.")
            reserved = json.loads(reserved_full_tracks.read_text(encoding="utf-8"))
            if reserved["checkpoint_sha256"] != reference_id:
                raise ValueError("The full-track report must match the baseline checkpoint.")
            reserved_ids = {song for rows in reserved["song_results"].values() for song in rows}
            test_ids = old_splits["test"]
            if set(test_ids) & (exposed | reserved_ids) or not (set(test_ids) | reserved_ids) <= set(ids):
                raise ValueError("Shared test and reserved full-track songs must be disjoint and in the archive.")
            held_out = reserved_ids | set(test_ids)
            remaining = [song for song in ids if song not in held_out]
            validation_size = round(len(remaining) * 0.15)
            splits = {"train": remaining[validation_size:], "validation": remaining[:validation_size],
                      "test": test_ids}
        elif exposed.intersection(splits["test"]):
            test_ids = [song for song in ids if song not in exposed][:holdout]
            if len(test_ids) != holdout:
                raise ValueError("Too few songs held out by both models. Increase --songs.")
            test_set = set(test_ids)
            remaining = [song for song in ids if song not in test_set]
            splits = {"train": remaining[holdout:], "validation": remaining[:holdout], "test": test_ids}
    return splits, reserved_ids
