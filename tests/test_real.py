import io, pickle
import pytest
from gnnsf.real import SafeUnpickler


def test_unpickler_blocks_arbitrary_code():
    class Evil:
        def __reduce__(self):
            import os
            return (os.system, ("echo pwned",))
    blob = pickle.dumps(Evil())
    with pytest.raises(pickle.UnpicklingError):
        SafeUnpickler(io.BytesIO(blob)).load()
