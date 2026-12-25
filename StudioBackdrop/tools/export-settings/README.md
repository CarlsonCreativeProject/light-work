# Export Settings

## Purpose

Choose the file format, depth and color space for a copy of the approved edit.

## Current behavior

HEIC uses 8-bit RGB and Apple ImageIO. The default output space is sRGB. Source ICC and Adobe RGB are also selectable. Light Work applies orientation before encoding and checks the reopened profile. See [formats.py](../../app/formats.py).

## Boundaries

Keep the working TIFF intact. Require an exact ICC match for other formats and for nonstandard HEIC profiles. The only permitted substitution is the macOS system sRGB profile for Little CMS sRGB.

## Verification

Run [format tests](../../tests/test_formats.py). Export a rotated Display P3 photo to HEIC with sRGB selected. Check the dimensions, orientation, capture fields and color against the source. Repeat with Source ICC and confirm that a substituted profile blocks delivery.

## Decisions

### 2026-12-25 · HEIC sRGB on macOS 15

Build 42 required byte-identical ICC data after reopening. ImageIO on macOS 15.6.1 returned the system sRGB profile instead of the 588-byte Little CMS profile. The verifier now accepts this substitution only when the returned ICC matches the system file exactly and both RGB transforms stay within half an 8-bit step on a 17 × 17 × 17 grid. This avoids rejecting the tested sRGB conversion. Saved settings and previous exports are unaffected.
