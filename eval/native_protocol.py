"""
Native-resolution protocol of the paper (primary benchmark).

`protocol/native_test_masks.npz` and `protocol/native_val_masks.npz` store, for
every Manga109-s image of the split: the image path, which page of the spread
was used, the top-left corner of the 512x512 crop, the bit-packed hole mask,
the draw seed, and two SHA-256 digests (masks, and the crop pixels the authors
evaluated). No corpus pixels are stored. `load_native` rebuilds the crops from
your own licensed copy and checks both digests, so a mismatch in your data or
in the protocol file fails loudly.

    from native_protocol import load_native
    images_u8, masks = load_native("native_test", root_dir="/path/to/Manga109s")
"""
import hashlib
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOL = os.path.join(HERE, "..", "protocol")


def load_native(name="native_test", root_dir=None, check_pixels=True):
    from PIL import Image
    d = np.load(os.path.join(PROTOCOL, f"{name}_masks.npz"), allow_pickle=False)
    shape = tuple(d["shape"])
    masks = np.unpackbits(d["masks_packed"], axis=-1)[..., :shape[-1]].reshape(shape)
    if hashlib.sha256(masks.tobytes()).hexdigest() != str(d["mask_sha256"]):
        raise ValueError(f"{name}: mask digest mismatch (protocol file corrupt)")
    root_dir = root_dir or os.environ.get("MANGA109_ROOT")
    if root_dir is None:
        raise ValueError("pass root_dir=<Manga109-s directory> or set MANGA109_ROOT")
    c = int(d["crop"])
    crops = np.empty((len(masks), c, c), np.uint8)
    for i, (p, (half, x0, y0)) in enumerate(zip(d["paths"], d["xy"])):
        g = np.asarray(Image.open(os.path.join(root_dir, str(p))).convert("L"), dtype=np.uint8)
        crops[i] = g[y0:y0 + c, x0:x0 + c]
    if check_pixels and hashlib.sha256(crops.tobytes()).hexdigest() != str(d["crop_sha256"]):
        raise ValueError(f"{name}: rebuilt crops differ from the authors' (different "
                         "Manga109-s version or image decoder?). Pass check_pixels=False "
                         "to proceed anyway.")
    return crops, masks


if __name__ == "__main__":
    for n in ("native_test", "native_val"):
        im, m = load_native(n)
        print(f"{n}: {len(m)} crops, hole area {m.mean():.4f}, digests OK")
