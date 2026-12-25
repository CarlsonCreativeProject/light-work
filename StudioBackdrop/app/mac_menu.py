"""Configure the native macOS window header and application menus."""

import ctypes
from functools import cache

from PySide6.QtCore import QCoreApplication, QTranslator


class _SettingsMenuTranslation(QTranslator):
    def isEmpty(self):
        return False

    def translate(self, context, sourceText, disambiguation=None, n=-1):
        if context in ("QMenuBar", "MAC_APPLICATION_MENU") and sourceText in ("Preferences...", "Preferences…"):
            return "Settings…"
        return None


def label_settings_menu():
    app = QCoreApplication.instance()
    if not hasattr(app, "_settings_menu_translation"):
        translator = _SettingsMenuTranslation(app)
        app.installTranslator(translator)
        app._settings_menu_translation = translator


@cache
def _appkit():
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    pointer = ctypes.c_void_p
    for function in (objc.objc_getClass, objc.sel_registerName):
        function.argtypes = [ctypes.c_char_p]
        function.restype = pointer

    def message(result, *arguments):
        return ctypes.CFUNCTYPE(result, pointer, pointer, *arguments)(("objc_msgSend", objc))

    return (
        objc.objc_getClass, objc.sel_registerName, message(pointer),
        message(pointer, ctypes.c_long), message(ctypes.c_long),
        message(ctypes.c_char_p), message(None, ctypes.c_long), message(None, pointer),
    )


def configure_window_header(view, *, unified):
    """Use AppKit's unified toolbar to center the traffic lights in the header."""
    classes, selector, get, _, _, _, send_integer, set_object = _appkit()
    window = get(view.winId(), selector(b"window"))
    if not window:
        return
    send_integer(window, selector(b"setTitleVisibility:"), 1)  # NSWindowTitleHidden
    if not unified or get(window, selector(b"toolbar")):
        return
    toolbar = get(classes(b"NSToolbar"), selector(b"new"))
    send_integer(toolbar, selector(b"setShowsBaselineSeparator:"), 0)
    send_integer(window, selector(b"setToolbarStyle:"), 3)  # NSWindowToolbarStyleUnified
    set_object(window, selector(b"setToolbar:"), toolbar)
    get(toolbar, selector(b"release"))


def trim_native_menus():
    classes, selector, get, at, count, utf8, send_integer, _ = _appkit()
    app = get(classes(b"NSApplication"), selector(b"sharedApplication"))
    bar = get(app, selector(b"mainMenu"))
    services = get(app, selector(b"servicesMenu"))
    fullscreen = selector(b"toggleFullScreen:")

    def title(item):
        return utf8(get(item, selector(b"title")), selector(b"UTF8String"))

    for index in range(count(bar, selector(b"numberOfItems"))):
        top = at(bar, selector(b"itemAtIndex:"), index)
        name = title(top)
        menu = get(top, selector(b"submenu"))
        length = count(menu, selector(b"numberOfItems"))
        # The Services item belongs to the application menu and may be localized.
        if services and index == 0:
            for position in range(length - 1, -1, -1):
                item = at(menu, selector(b"itemAtIndex:"), position)
                if get(item, selector(b"submenu")) == services:
                    send_integer(menu, selector(b"removeItemAtIndex:"), position)
        if name == b"Edit":
            # AppKit appends system features after the last authored action.
            # Use that boundary instead of matching their localized titles.
            for position in range(length):
                item = at(menu, selector(b"itemAtIndex:"), position)
                if title(item) == b"Clear Selection":
                    for extra in range(length - 1, position, -1):
                        send_integer(menu, selector(b"removeItemAtIndex:"), extra)
                    break
        elif name == b"View":
            for position in range(length - 1, -1, -1):
                item = at(menu, selector(b"itemAtIndex:"), position)
                if get(item, selector(b"action")) == fullscreen:
                    send_integer(menu, selector(b"removeItemAtIndex:"), position)
