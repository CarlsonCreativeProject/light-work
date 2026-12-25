# Save Approved to Lightroom

## Purpose

Return the approved revision to Lightroom while protecting the source photo.

## Current behavior

[Delivery](../../app/delivery.py) stages and verifies the output before handing it to Lightroom. HEIC uses [ImageIO](../../app/apple_imageio.py) and the [export profile check](../export-settings/README.md). A failed verification removes the staged output.

## Boundaries

Require a single RGB image with the selected depth, dimensions and profile, upright orientation and no development XMP. Keep Lightroom confirmation separate from successful file creation.

## Verification

Run [delivery tests](../../tests/test_delivery.py) and [format tests](../../tests/test_formats.py). On a Mac with native HEIC support, use `--preflight --check-heic` to check the synthetic photo's color and capture metadata. In a disposable catalog, confirm a HEIC return and a repeat save using photo copies.

## Decisions

### 2026-12-25 · HEIC readback

Build 42 rejected all nonidentical profile bytes. Delivery and [preflight](../../app/preflight.py) now use the same restricted sRGB check because macOS 15.6.1 substituted the system profile during readback. The capture tag and RGB error checks remain in preflight. Existing sessions and delivered files require no migration.
