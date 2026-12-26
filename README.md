# Light Work

Light Work is a studio background editor for Lightroom Classic. Review a batch in Grid, refine a subject or backdrop in Retouch, then return approved edits to your catalog as separate files.

Light Work requires an Apple silicon Mac with an M-series chip, macOS 15 Sequoia or newer and a compatible version of Adobe Lightroom Classic. Intel Macs, Windows and the cloud version of Lightroom are unsupported.

We tested the standalone app in virtual machines running macOS 15.6.1 and 26.6.2. Live Lightroom Classic integration remains untested on both systems. The development Mac runs macOS 27.2.1.

**Light Work 0.1.2 beta** includes all six models in one download. Developers who build from source supply the model files separately.

## For photographers

Use the matching 0.1.2 disk image and follow the [Mac installation and recovery guide](INSTALL.md). Begin with a disposable catalog and copies of your photos. Pay particular attention to hair, hands, cast shadows and faint marks in seamless paper. Compare at full resolution before approving.

Open **Help → Check for Updates…** to [check for new betas and manage signed updates](INSTALL.md#checking-for-updates). From 0.1.1, use the signed 85.4 MB update. From 0.1.0, install 0.1.2 manually with the full 1.48 GB disk image.

Light Work returns TIFF, JPEG, PNG and HEIC to Lightroom. On a supported Mac, choose **HEIC** in Export Settings for a compressed 8-bit photo. Light Work uses Apple ImageIO to write and reopen the file. On macOS 15, ImageIO may use Apple’s [equivalent sRGB profile](StudioBackdrop/tools/export-settings/README.md). If verification fails with a custom source profile, choose sRGB or save a 16-bit TIFF. Choose 16-bit TIFF for a lossless master. AVIF encoding remains separate from Lightroom delivery.

See [photo processing and privacy](INSTALL.md#photo-processing-and-privacy) before testing. The packaged app restricts the detector’s network access. Running the Python source directly uses the SDK’s standard behavior.

## Matching source and downloads

Download [Light Work 0.1.2 on GitHub](https://github.com/CarlsonCreativeProject/light-work/releases/tag/v0.1.2). Use `SHA256SUMS.txt` from the same release to check each download. To rebuild the app, use all three source archives listed below.

| File | Contents |
| --- | --- |
| `Light-Work-0.1.2.dmg` | 1.48 GB disk image with the Mac app, Lightroom plug-in, detector, six models and notices |
| `Light-Work-0.1.1-to-0.1.2.zip` | 85.4 MB incremental update from 0.1.1 |
| `Light-Work-0.1.1-to-0.1.2.zip.sig` | Signature for the incremental update |
| `Light-Work-0.1.2-source.tar.gz` | Full matching application, plug-in and engine source, tests, build scripts and input manifest |
| `Light-Work-0.1.2-YOLO11n-pose-source.zip` | Pose checkpoint, Ultralytics source, training configuration and reconstructed export procedure |
| `Light-Work-0.1.2-runtime-sources.tar.gz` | Runtime sources, notices, library replacement instructions, build inputs and the input restoration script |
| `SHA256SUMS.txt` | SHA-256 checksums for all six files above |

See [building from the release archives](BUILDING.md#build-from-release-archives) and [third-party notices](THIRD-PARTY-NOTICES.md) for details.

## For developers

1. Follow [Building Light Work](BUILDING.md) to prepare a Python 3.12 environment and run the source tests.
2. Try the [standalone engine](Code-Only-Method/studio-backdrop/README.md) with your own foreground mask, or provision the [model files](MODEL-FILES.md) for the full app.
3. Use the [Lightroom plug-in](StudioBackdrop/Lightwork.lrplugin/) and [desktop source](StudioBackdrop/app/) from the same version. The [packaging scripts](StudioBackdrop/packaging/) create local test builds and verify release inputs.

Read [Contributing](CONTRIBUTING.md) before reporting a problem or proposing a change. Keep photos, Lightroom catalogs and machine-specific logs out of public issues.

## License

Light Work is free software. You may redistribute and modify the original Light Work code under the [GNU Affero General Public License, version 3 only](LICENSE) (`AGPL-3.0-only`). It comes without warranty, including any implied warranty of merchantability or fitness for a particular purpose.

The [Studio Backdrop engine](Code-Only-Method/studio-backdrop/LICENSE) remains under Apache-2.0. Read [Third-party notices](THIRD-PARTY-NOTICES.md) for the scope of the source license and the separate terms for dependencies and models.
