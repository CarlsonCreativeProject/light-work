"""Color conversion at the display boundary."""

import ctypes
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import imagecodecs
import cv2 as cv
import numpy as np
from PySide6.QtGui import QColorSpace, QGuiApplication, QImage
from studio_backdrop import color, image_io


@lru_cache(maxsize=1)
def srgb_profile():
    return color.srgb()


@dataclass(frozen=True)
class DisplayTarget:
    dpr: float = 1.0
    profile: bytes = b""
    screen_identity: tuple[str, str] = ("", "")

    @classmethod
    def for_window(cls, window):
        profile = None
        try:
            if QGuiApplication.platformName() == "cocoa":
                profile = _cocoa_backing_profile(window)
            elif sys.platform == "win32" and window.screen() is not None:
                profile = _windows_profile(window.winId())
        except (OSError, AttributeError, ValueError):
            pass
        screen = window.screen()
        identity = (screen.name(), screen.serialNumber()) if screen is not None else ("", "")
        return cls(window.devicePixelRatio(), profile or srgb_profile(), identity)


def _cocoa_backing_profile(window):
    # Qt's Cocoa backing store inherits the NSWindow color space. ColorSync
    # then presents that backing space on the current physical monitor.
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    selector = objc.sel_registerName
    selector.argtypes = [ctypes.c_char_p]
    selector.restype = ctypes.c_void_p

    def send(receiver, name, result=ctypes.c_void_p):
        method = ctypes.CFUNCTYPE(result, ctypes.c_void_p, ctypes.c_void_p)
        return method(("objc_msgSend", objc))(receiver, selector(name))

    native = send(window.winId(), b"window")
    space = send(native, b"colorSpace")
    profile = send(space, b"ICCProfileData")
    if profile:
        size = send(profile, b"length", ctypes.c_size_t)
        if size:
            return ctypes.string_at(send(profile, b"bytes"), size)
    return None


def _windows_profile(hwnd):
    from ctypes import wintypes

    class MonitorInfo(ctypes.Structure):
        _fields_ = [
            ("size", wintypes.DWORD),
            ("monitor", wintypes.RECT),
            ("work", wintypes.RECT),
            ("flags", wintypes.DWORD),
            ("device", wintypes.WCHAR * 32),
        ]

    user = ctypes.WinDLL("user32")
    user.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
    user.MonitorFromWindow.restype = wintypes.HANDLE
    user.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(MonitorInfo)]
    monitor = user.MonitorFromWindow(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
    info = MonitorInfo()
    info.size = ctypes.sizeof(info)
    if not user.GetMonitorInfoW(monitor, ctypes.byref(info)):
        return None

    gdi = ctypes.WinDLL("gdi32")
    gdi.CreateDCW.argtypes = [wintypes.LPCWSTR] * 3 + [ctypes.c_void_p]
    gdi.CreateDCW.restype = wintypes.HDC
    gdi.GetICMProfileW.argtypes = [
        wintypes.HDC, ctypes.POINTER(wintypes.DWORD), wintypes.LPWSTR,
    ]
    gdi.DeleteDC.argtypes = [wintypes.HDC]
    dc = gdi.CreateDCW(info.device, info.device, None, None)
    if not dc:
        return None
    try:
        size = wintypes.DWORD(32768)
        path = ctypes.create_unicode_buffer(size.value)
        if gdi.GetICMProfileW(dc, ctypes.byref(size), path):
            return Path(path.value).read_bytes()
        return None
    finally:
        gdi.DeleteDC(dc)


def native_image(rgb, profile):
    """Hold RGB and its original input profile until a monitor is selected."""
    space = QColorSpace.fromIccProfile(profile)
    if not space.isValid():
        values = rgb.astype(np.float32) / np.iinfo(rgb.dtype).max
        rgb = np.rint(color.encode(color.convert(values, profile).clip(0, 1)) * 65535).astype(np.uint16)
        space = QColorSpace(QColorSpace.NamedColorSpace.SRgb)
    height, width = rgb.shape[:2]
    if rgb.dtype.kind == "u" and rgb.dtype.itemsize == 2:
        pixels = np.full((height, width, 4), 65535, dtype=np.uint16)
        pixels[:, :, :3] = rgb
        fmt = QImage.Format.Format_RGBX64
    else:
        pixels = np.ascontiguousarray(rgb)
        fmt = QImage.Format.Format_RGB888
    image = QImage(pixels.data, width, height, pixels.strides[0], fmt).copy()
    image.setColorSpace(space)
    return image


def preview_pixels(values, edge):
    height, width = values.shape[:2]
    scale = min(1, edge / max(height, width))
    if scale == 1:
        return np.ascontiguousarray(values)
    return cv.resize(
        values, (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv.INTER_AREA,
    )


def preview_in_transfer_folder(path, rendition):
    """Recognize old preview files that could be shared by several photos."""
    return bool(path and rendition and Path(path).parent == Path(rendition).parent)


def local_preview(event):
    photo = image_io.read(event["preview"])
    return native_image(photo.rgb, photo.icc)


def to_display(image, target):
    if image.isNull() or not image.colorSpace().isValid():
        return image
    profile = target.profile or srgb_profile()
    space = QColorSpace.fromIccProfile(profile)
    if not space.isValid():
        space = QColorSpace(QColorSpace.NamedColorSpace.SRgb)
    return image.convertedToColorSpace(space)


def tile_image(rgb, profile, target):
    """Use LittleCMS for the source/destination pair, including LUT profiles."""
    destination = target.profile or srgb_profile()
    if profile != destination:
        values = rgb.astype(np.float32) / np.iinfo(rgb.dtype).max
        try:
            values = imagecodecs.cms_transform(
                values, profile, destination, colorspace="rgb", outcolorspace="rgb", intent=1,
            )
        except (ValueError, RuntimeError):
            return to_display(native_image(rgb, profile), target)
        rgb = np.rint(values.clip(0, 1) * 255).astype(np.uint8)
    elif rgb.dtype.kind == "u" and rgb.dtype.itemsize == 2:
        rgb = ((rgb.astype(np.uint32) + 128) // 257).astype(np.uint8)
    else:
        rgb = np.ascontiguousarray(rgb)
    height, width = rgb.shape[:2]
    return QImage(rgb.data, width, height, rgb.strides[0], QImage.Format.Format_RGB888).copy()
