"""Select a packed decoder once per matrix, independent of the input bit depth."""

import triton
import triton.language as tl

if __package__:
    from . import scale6_device as single
    from . import twin_device as paired
else:
    import scale6_device as single
    import twin_device as paired


read_paired = paired.read_pair
read_single = single.read_pair


def decoder(fields):
    if "codec" in fields and fields["codec"].item() == paired.TWIN:
        return paired
    return single


def decode_groups(fields, size):
    return decoder(fields).decode_groups(fields, size)


def attach(op, data, shape, direction):
    return decoder(data).attach(op, data, shape, direction)


@triton.jit
def read_combined(
    Q, MULT, index, mask, WB: tl.constexpr, BOOK: tl.constexpr, WG, COUNT
):
    if WB == 2 and BOOK == 128:
        return read_paired(Q, MULT, index, mask, WB, BOOK, WG, COUNT)
    else:
        return read_single(Q, MULT, index, mask, WB, BOOK, WG, COUNT)
