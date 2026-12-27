"""Named refusals at preparation, transformation, and durable boundaries."""


class SegmentError(ValueError):
    """A request cannot satisfy the segment contract."""


class UnsupportedLaneError(SegmentError):
    pass


class UnsupportedContinuationLeafError(SegmentError):
    pass


class UnsupportedOwnerError(SegmentError):
    pass


class UnsupportedDynamicLeafError(SegmentError):
    pass


class UnsupportedOpaqueSourceError(SegmentError):
    pass


class UnsupportedPersistedVJPError(SegmentError):
    pass


class BindingMismatchError(SegmentError):
    pass


class ParameterMismatchError(BindingMismatchError):
    pass


class TangentDirectionMismatchError(BindingMismatchError):
    pass


class SchemaMismatchError(SegmentError):
    pass


class IncompleteManifestError(SegmentError):
    pass


class ChecksumMismatchError(SegmentError):
    pass


class ContinuationStructureError(SegmentError):
    pass


class ChunkRangeError(SegmentError):
    pass
