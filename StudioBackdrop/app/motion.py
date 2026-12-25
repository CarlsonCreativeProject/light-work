"""Read the operating system's animation preference at the start of an interaction."""

import ctypes
from functools import cache
import sys

from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QStyle


@cache
def _macos_motion_reader():
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    get_class = objc.objc_getClass
    get_class.argtypes = [ctypes.c_char_p]
    get_class.restype = ctypes.c_void_p
    selector = objc.sel_registerName
    selector.argtypes = [ctypes.c_char_p]
    selector.restype = ctypes.c_void_p
    pointer_message = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
    bool_message = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    workspace = pointer_message(("objc_msgSend", objc))(
        get_class(b"NSWorkspace"), selector(b"sharedWorkspace")
    )
    read = bool_message(("objc_msgSend", objc))
    reduce_motion = selector(b"accessibilityDisplayShouldReduceMotion")
    return lambda: read(workspace, reduce_motion)


def reduce_motion_enabled():
    if sys.platform == "darwin" and QGuiApplication.platformName() == "cocoa":
        try:
            return _macos_motion_reader()()
        except (OSError, AttributeError):
            pass
    style = QApplication.style()
    return style is not None and style.styleHint(QStyle.StyleHint.SH_Widget_Animation_Duration) == 0
