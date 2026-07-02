# Public Data Policy

This repository is public-safe by default because the included demonstration images are synthetic and generated locally by the demo code.

## Allowed

- Synthetic images created by `src/synthetic_data.py` are safe to commit.
- Self-owned sanitized images may be added later only if public sharing is permitted and the image has been reviewed for sensitive content.

## Not Allowed

- Raw, private, or project images must not be committed.
- Internal test data must not be committed.
- Old private repository assets must not be copied into this repository.
- Cached images, temporary crops, unpublished measurements, and confidential engineering information must not be committed.

## Current v0.1 Rule

For now, use only synthetic images unless a self-owned sanitized cropped image is explicitly provided for this public demo.
