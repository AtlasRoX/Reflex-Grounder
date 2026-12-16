"""Minimal protobuf wire-format and TFRecord readers, so the dataset tools need no TensorFlow or generated proto code."""
from __future__ import annotations

import struct
from typing import Any, BinaryIO, Iterator


def varint(buf: bytes, i: int) -> tuple[int, int]:
    shift = 0
    out = 0
    while True:
        b = buf[i]
        i += 1
        out |= (b & 0x7F) << shift
        if b < 0x80:
            return out, i
        shift += 7


def fields(buf: bytes) -> Iterator[tuple[int, int, Any]]:
    """Yields (field number, wire type, value): ints for varint/fixed, bytes for length-delimited."""
    i = 0
    n = len(buf)
    while i < n:
        key, i = varint(buf, i)
        num, wt = key >> 3, key & 7
        if wt == 0:
            v, i = varint(buf, i)
        elif wt == 1:
            v = struct.unpack_from("<q", buf, i)[0]
            i += 8
        elif wt == 2:
            ln, i = varint(buf, i)
            v = buf[i:i + ln]
            i += ln
        elif wt == 5:
            v = struct.unpack_from("<i", buf, i)[0]
            i += 4
        else:
            raise ValueError(f"unsupported wire type {wt}")
        yield num, wt, v


def signed32(v: int) -> int:
    """An int32 field encoded as a varint: negative values arrive as 64-bit two's complement."""
    v &= 0xFFFFFFFF
    return v - (1 << 32) if v & 0x80000000 else v


def packed_varints(buf: bytes) -> list[int]:
    out, i = [], 0
    while i < len(buf):
        v, i = varint(buf, i)
        out.append(v)
    return out


def tfrecords(stream: BinaryIO) -> Iterator[bytes]:
    """Records of a TFRecord stream: u64 length, u32 length CRC, data, u32 data CRC (CRCs are not checked)."""
    while True:
        head = stream.read(12)
        if len(head) < 12:
            return
        (ln,) = struct.unpack("<Q", head[:8])
        data = stream.read(ln)
        stream.read(4)
        if len(data) < ln:
            return
        yield data


def example_features(record: bytes, wanted: set[str]) -> dict[str, list]:
    """tf.train.Example -> {key: list of values} for the [wanted] keys (bytes, floats or ints)."""
    out: dict[str, list] = {}
    for num, _, features in fields(record):
        if num != 1:
            continue
        for fnum, _, entry in fields(features):
            if fnum != 1:
                continue
            key, value = None, None
            for enum, _, ev in fields(entry):
                if enum == 1:
                    key = ev.decode("utf-8")
                elif enum == 2:
                    value = ev
            if key not in wanted or value is None:
                continue
            for kind, _, lst in fields(value):
                vals: list = []
                for lnum, lwt, lv in fields(lst):
                    if lnum != 1:
                        continue
                    if kind == 1:
                        vals.append(lv)
                    elif kind == 2:
                        vals.extend(struct.unpack(f"<{len(lv) // 4}f", lv) if lwt == 2 else [lv])
                    elif kind == 3:
                        vals.extend(packed_varints(lv) if lwt == 2 else [lv])
                out[key] = vals
    return out
