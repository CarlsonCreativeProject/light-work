# Light Work

Light Work is a studio background editor for Lightroom Classic on Apple Silicon Macs. The current build requires macOS 27.0 or later. Review a batch in Grid, refine a subject or backdrop in Retouch, then return approved edits to your catalog as separate files.

**0.1.0 is in beta preparation.** This checkout is for developers. A verified public installer is still pending. The app runs locally with separately provisioned models.

## For photographers

When a verified beta is available, follow the [Mac installation and recovery guide](INSTALL.md). Begin with a disposable catalog and copies of your photos. Pay particular attention to hair, hands, cast shadows and faint marks in seamless paper. Compare at full resolution before approving.

## For developers

1. Follow [Building Light Work](BUILDING.md) to prepare a Python 3.12 environment and run the source tests.
2. Try the [standalone engine](Code-Only-Method/studio-backdrop/README.md) with your own foreground mask, or provision the [model files](MODEL-FILES.md) for the full app.
3. Use the [Lightroom plug-in](StudioBackdrop/Lightwork.lrplugin/) and [desktop source](StudioBackdrop/app/) from the same version. The [packaging scripts](StudioBackdrop/packaging/) create local test builds and verify release inputs.

Read [Contributing](CONTRIBUTING.md) before reporting a problem or proposing a change. Keep photos, Lightroom catalogs and machine-specific logs out of public issues.

## License

Light Work is free software. You may redistribute and modify the original Light Work code under the [GNU Affero General Public License, version 3 only](LICENSE) (`AGPL-3.0-only`). It comes without warranty, including any implied warranty of merchantability or fitness for a particular purpose.

The [Studio Backdrop engine](Code-Only-Method/studio-backdrop/LICENSE) remains under Apache-2.0. Read [Third-party notices](THIRD-PARTY-NOTICES.md) for the scope of the source license and the separate terms for dependencies and models.
