# Install Light Work for Lightroom Classic

These instructions cover the 0.1.0 beta, build 38. For a local build, see [Building Light Work](BUILDING.md).

Light Work helps studio photographers clean up backgrounds while keeping control of the subject, edges and shadows. Start with Lightroom’s rendering, review the batch in Grid and fine-tune individual photos in Retouch. Return approved versions to the catalog beside your originals.

## Before you start

- You need an Apple Silicon Mac running macOS 27.0 or later and Adobe Lightroom Classic. The current MLX libraries target macOS 27.0. The app rehearsal ran on macOS 27.2.1. The three-photo rehearsal used Lightroom Classic 16.0.1 on build 35. This beta does not support Intel Macs or Windows.
- Use a test catalog and copies of your photos. Start with a small batch. Full-resolution TIFFs, masks and revision history can use substantial disk space.
- This beta has local signatures and no Apple notarization. macOS may block it and managed Macs may prevent installation. Read [Apple’s guidance](https://support.apple.com/en-us/102445). If you cannot verify the source or see a malware or damage warning, stop. Leave system protections enabled.

## Photo processing and privacy

Light Work analyzes photos locally. The [MediaPipe Tasks notice](https://pypi.org/project/mediapipe/#description) describes separate usage and performance reporting to Google. Starting with build 36, the packaged Mac app launches its hand and hair detector with direct network access blocked. If macOS cannot apply the restriction, automatic subject detection can fail. Keep the folder together and include the macOS version in any bug report. Never attach your photos or catalog to a public issue.

## Install

1. Download `Light-Work-0.1.0.dmg` and `SHA256SUMS.txt` from the same GitHub release. In Terminal, type `shasum -a 256`, add a space, drag the disk image into Terminal and press Return. Compare the result with the line for `Light-Work-0.1.0.dmg` in `SHA256SUMS.txt`. Stop if they differ.
2. Open the disk image. Drag **Light Work** (the folder with the app icon) to **Applications**. Wait for copying to finish, then eject the disk image. Keep the app, plug-in, helper and models together in that folder. If you already have a copy, finish any retained sessions and preserve your old folder before installing.
3. In Lightroom Classic, open **File → Plug-in Manager → Add**. Choose **Applications → Light Work → Lightwork.lrplugin**. Enable only one Light Work entry.
4. In Library, select a test copy and choose **Library → Plug-in Extras → Open in Light Work**. Check **Light Work → About Light Work** for the version.
5. Inspect the selection and cleanup. Approve a photo, choose **Save Approved to Lightroom** and start with 16-bit TIFF. Verify the returned file before closing the session.

## Source and library replacements

The [matching source archives](README.md#matching-source-and-downloads) belong with the same beta download. The installed folder contains `Notices`. For compatible Qt library replacements, see [library replacement instructions](THIRD-PARTY-NOTICES.md#qt-and-library-replacement). Keep the original app for recovery.

## Recovery and removal

To resume a retained session, return to the same catalog and choose **Library → Plug-in Extras → Recover Light Work Session**. If Lightroom did not confirm a saved photo, use **File → Retry Delivery** in Light Work.

Finish your sessions before switching builds. Close Light Work, remove its entry in Plug-in Manager and move just the installed Light Work folder to the Trash. To roll back, add the previous folder’s plug-in again. This does not clear preferences or caches. Keep your catalogs and photos.

## Feedback

Include the app build, macOS version, Mac model, Lightroom Classic version and steps to reproduce the problem. Public reports are visible to everyone. Omit private photos, catalog files, full file paths and identifying details.
