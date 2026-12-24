"""CUDA fabric mappings owned by a quiesceable MegaMoE workspace."""
from contextlib import ExitStack

from cuda.bindings import driver as cu


_FABRIC = cu.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC


def _checked(result):
    status, *values = result
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"MegaMoE CUDA fabric mapping failed: {status!r}")
    return values


def export_buffer(buffer):
    ptr = buffer.data_ptr()
    start, size = _checked(cu.cuMemGetAddressRange(ptr))
    offset = ptr - int(start)
    if offset + buffer.nbytes > size:
        raise ValueError("MegaMoE workspace spans multiple CUDA allocations")
    handle, = _checked(cu.cuMemRetainAllocationHandle(ptr))
    try:
        fabric, = _checked(cu.cuMemExportToShareableHandle(handle, _FABRIC, 0))
        return bytes(fabric.data), size, offset, buffer.nbytes
    finally:
        _checked(cu.cuMemRelease(handle))


def map_buffer(buffer, descriptor, lifetime: ExitStack):
    raw, size, offset, length = descriptor
    if length != buffer.nbytes or offset < 0 or offset + length > size or len(raw) != 64:
        raise ValueError("Incompatible MegaMoE peer allocation")
    handle, = _checked(cu.cuMemImportFromShareableHandle(raw, _FABRIC))
    try:
        base, = _checked(cu.cuMemAddressReserve(size, 0, 0, 0))
        lifetime.callback(lambda: _checked(cu.cuMemAddressFree(base, size)))
        _checked(cu.cuMemMap(base, size, 0, handle, 0))
        lifetime.callback(lambda: _checked(cu.cuMemUnmap(base, size)))
        access = cu.CUmemAccessDesc()
        access.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = buffer.device.index
        access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        _checked(cu.cuMemSetAccess(base, size, [access], 1))
        return int(base) + offset
    finally:
        _checked(cu.cuMemRelease(handle))
