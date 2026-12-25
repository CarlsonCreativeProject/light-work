"""Desktop entry point for Light Work."""

import argparse
import json
import multiprocessing
import sqlite3
import sys
from pathlib import Path
from uuid import UUID

if not __package__ and not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from StudioBackdrop.app import models, preflight, recovery
from StudioBackdrop.app.version import VERSION


def _desktop_application():
    from PySide6.QtWidgets import QApplication

    from StudioBackdrop.app.app_icon import set_dock_icon

    app = QApplication(sys.argv[:1])
    app.setApplicationName("Light Work")
    app.setApplicationDisplayName("Light Work")
    app.setApplicationVersion(VERSION)
    set_dock_icon(app)
    return app


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--update-install":
        from StudioBackdrop.app import update_install
        return update_install.main(argv[1:])
    if argv and argv[0] == "--models":
        return models.main(argv[1:])
    if argv and argv[0] == "--preflight":
        parser = argparse.ArgumentParser(description=preflight.__doc__)
        parser.add_argument("bundle", nargs="?", type=Path)
        parser.add_argument("--check-heic", action="store_true", help="Test native HEIC export and readback.")
        args = parser.parse_args(argv[1:])
        if args.bundle is None and not getattr(sys, "frozen", False):
            parser.error("Supply an installation path when running from source.")
        report = preflight.preflight(args.bundle or preflight.frozen_installation())
        if args.check_heic:
            preflight.check_heic(report)
        print(json.dumps(report))
        return 0 if report["ok"] else 1
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=Path)
    parser.add_argument("--catalog")
    parser.add_argument("--token")
    args = parser.parse_args(argv)
    if bool(args.catalog) != bool(args.token):
        parser.error("--catalog and --token must be supplied together")
    if getattr(sys, "frozen", False):
        report = preflight.preflight(preflight.frozen_installation())
        if not report["ok"]:
            from PySide6.QtWidgets import QMessageBox
            message = "\n".join(report["errors"])
            print(message, file=sys.stderr)
            app = _desktop_application()
            QMessageBox.critical(None, "Light Work", message)
            return 1

    from PySide6.QtWidgets import QMessageBox

    app = _desktop_application()

    from StudioBackdrop.app.scheduler import load_manifest
    from StudioBackdrop.app.window import open_session

    try:
        manifest = load_manifest(args.session)
        root = args.session.resolve(strict=True)
        with recovery.session_lock(root):
            if args.token:
                if str(UUID(args.token)) != args.token:
                    raise ValueError("Invalid Lightroom listener token")
                if manifest["catalog_id"] != args.catalog:
                    raise ValueError("Open the original Lightroom catalog to recover this session")
                rows = recovery.recover(root, args.catalog)
                if not rows:
                    raise ValueError("There is no remaining work in this session")
                window = open_session(root, recovered=rows, token=args.token)
                (root / f"host-{args.token}.ready").touch(exist_ok=False)
            else:
                window = open_session(root)
            window.show()
            return app.exec()
    except (OSError, ValueError, sqlite3.Error) as exc:
        QMessageBox.warning(None, "Light Work", str(exc))
        return 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
