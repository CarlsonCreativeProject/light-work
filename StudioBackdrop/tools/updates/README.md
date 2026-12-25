# Check for Updates

## Purpose

Let photographers find betas, install a verified incremental update after editing and restore the previous installation.

## Current behavior

Open **Help → Check for Updates…**. Checking and installing automatically are separate opt-ins. The [feed reader](../../app/update_feed.py) checks the first 100 public releases for the highest published numeric version with a matching Mac DMG. An automatic check occurs on opening the app at most once every 24 hours. The [dialog](../../app/updates.py) offers installation only with the exact source-to-target ZIP and signature. See the [user guide](../../../INSTALL.md#checking-for-updates).

## Boundaries

Only the [GitHub downloader](../../app/update_download.py) fetches update files. [Staging](../../app/delta.py) verifies a detached signature before parsing, then compares the complete installed and reconstructed trees with the signed manifest. The [helper](../../app/update_install.py) waits for both applications, exchanges the entire folder atomically on the same volume and checks it again. It never edits photos or the catalog. No privilege escalation, forced quit or silent full installer download.

## Verification

Run the tests for [GitHub](../../tests/test_update_feed.py), [downloads](../../tests/test_update_download.py), [staging](../../tests/test_delta.py), [installation](../../tests/test_update_install.py) and [UI](../../tests/test_updates.py). Before publication, use [release_update.py](../../packaging/release_update.py) on verified extractions of eligible releases. Confirm manual rollback, altered-patch rejection and restoration on a forced postflight failure using disposable copies.

## Decisions

### 2026-12-24 · Build 40

Build 39 only linked to GitHub. Signed incremental packages let existing users reuse unchanged models and libraries. Keep the previous installation for rollback. Finish retained sessions first because the updater cannot migrate or undo session changes.

### 2026-12-24 · Build 39

Build 38 had no checker. Manual checks and optional notices made published betas discoverable without requiring a network connection for editing.
