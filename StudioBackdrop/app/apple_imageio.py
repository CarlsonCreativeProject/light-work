"""Single-image HEIC conversion through the macOS system frameworks."""

import ctypes as ct
import sys
from contextlib import ExitStack
from functools import lru_cache


class _Range(ct.Structure):
    _fields_ = [("location", ct.c_long), ("length", ct.c_long)]


class _ImageIO:
    def __init__(self):
        cf = ct.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        io = ct.CDLL("/System/Library/Frameworks/ImageIO.framework/ImageIO")
        ref, index = ct.c_void_p, ct.c_long

        def bind(lib, name, result, *args):
            function = getattr(lib, name)
            function.restype = result
            function.argtypes = args
            return function

        self.release = bind(cf, "CFRelease", None, ref)
        self.equal = bind(cf, "CFEqual", ct.c_bool, ref, ref)
        self.string = bind(cf, "CFStringCreateWithCString", ref, ref, ct.c_char_p, ct.c_uint32)
        self.array_count = bind(cf, "CFArrayGetCount", index, ref)
        self.contains = bind(cf, "CFArrayContainsValue", ct.c_bool, ref, _Range, ref)
        self.data = bind(cf, "CFDataCreate", ref, ref, ct.c_char_p, index)
        self.buffer = bind(cf, "CFDataCreateMutable", ref, ref, index)
        self.length = bind(cf, "CFDataGetLength", index, ref)
        self.bytes = bind(cf, "CFDataGetBytePtr", ref, ref)
        self.number = bind(cf, "CFNumberCreate", ref, ref, index, ref)
        self.dictionary = bind(cf, "CFDictionaryCreate", ref, ref, ref, ref, index, ref, ref)
        self.quality = ref.in_dll(io, "kCGImageDestinationLossyCompressionQuality")
        self.read_types = bind(io, "CGImageSourceCopyTypeIdentifiers", ref)
        self.write_types = bind(io, "CGImageDestinationCopyTypeIdentifiers", ref)
        self.source = bind(io, "CGImageSourceCreateWithData", ref, ref, ref)
        self.source_type = bind(io, "CGImageSourceGetType", ref, ref)
        self.count = bind(io, "CGImageSourceGetCount", ct.c_size_t, ref)
        self.destination = bind(io, "CGImageDestinationCreateWithData", ref, ref, ref, ct.c_size_t, ref)
        self.add = bind(io, "CGImageDestinationAddImageFromSource", None, ref, ref, ct.c_size_t, ref)
        self.finalize = bind(io, "CGImageDestinationFinalize", ct.c_bool, ref)

    def own(self, stack, obj):
        if not obj:
            raise OSError("Apple ImageIO could not create the requested object.")
        stack.callback(self.release, obj)
        return obj

    def identifier(self, stack, name):
        return self.own(stack, self.string(None, name, 0x08000100))  # UTF-8

    def check_source(self, stack, data, expected):
        source = self.own(stack, self.source(data, None))
        actual = self.source_type(source)
        if not actual or not self.equal(actual, expected) or self.count(source) != 1:
            raise ValueError("Expected a single image of the requested type.")
        return source

    def convert(self, content, *, encoding):
        with ExitStack() as stack:
            heic = self.identifier(stack, b"public.heic")
            tiff = self.identifier(stack, b"public.tiff")
            input_type, output_type = (tiff, heic) if encoding else (heic, tiff)
            data = self.own(stack, self.data(None, content, len(content)))
            source = self.check_source(stack, data, input_type)
            output = self.own(stack, self.buffer(None, 0))
            destination = self.own(stack, self.destination(output, output_type, 1, None))
            options = None
            if encoding:
                # kCFNumberDoubleType. The key and value outlive this non-retaining dictionary.
                quality = self.own(stack, self.number(None, 13, ct.byref(ct.c_double(1.0))))
                options = self.own(stack, self.dictionary(
                    None, ct.byref(self.quality), ct.byref(ct.c_void_p(quality)), 1, None, None,
                ))
            self.add(destination, source, 0, options)
            if not self.finalize(destination) or not self.length(output):
                raise OSError("Apple ImageIO could not finish converting the image.")
            self.check_source(stack, output, output_type)
            return ct.string_at(self.bytes(output), self.length(output))


@lru_cache(maxsize=1)
def _framework():
    if sys.platform != "darwin":
        raise OSError("HEIC requires Apple ImageIO on macOS.")
    return _ImageIO()


def reason() -> str | None:
    try:
        io = _framework()
        with ExitStack() as stack:
            for copy_types in (io.read_types, io.write_types):
                types = io.own(stack, copy_types())
                for name in (b"public.heic", b"public.tiff"):
                    if not io.contains(types, _Range(0, io.array_count(types)), io.identifier(stack, name)):
                        return "HEIC requires Apple ImageIO with HEIC and TIFF reading and writing support."
    except (OSError, AttributeError, ValueError):
        return "HEIC requires Apple ImageIO on macOS."
    return None


def encode(tiff_bytes: bytes) -> bytes:
    return _framework().convert(tiff_bytes, encoding=True)


def decode(heic_bytes: bytes) -> bytes:
    return _framework().convert(heic_bytes, encoding=False)
