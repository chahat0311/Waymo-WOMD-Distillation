"""Minimal TFRecord reader/writer: no TensorFlow needed.
Record format: uint64 length | uint32 masked-crc(length) | bytes | uint32 masked-crc(data).
CRCs are skipped on read (files come straight from Waymo's bucket)."""
import struct


def read_records(path):
    with open(path, "rb") as f:
        while True:
            head = f.read(8)
            if len(head) < 8:
                return
            (n,) = struct.unpack("<Q", head)
            f.read(4)
            data = f.read(n)
            f.read(4)
            if len(data) < n:
                return
            yield data


def write_records(path, records):
    """Writer with zeroed CRCs: only used for synthetic test data."""
    with open(path, "wb") as f:
        for r in records:
            f.write(struct.pack("<Q", len(r)) + b"\0" * 4 + r + b"\0" * 4)
