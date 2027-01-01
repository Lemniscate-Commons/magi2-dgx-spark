# SPDX-License-Identifier: Apache-2.0
"""Human comparison of pinned hard cuts. No rating, ranking or automated selection."""
from magi2_gb10.runtime import edit_media as io
from magi2_gb10.runtime.edit_media import require


def _lab(rgb):
    """Convert display RGB bytes as sRGB to CIE L*a*b* with a D65 reference white."""
    import numpy as np

    x = rgb.astype(np.float64) / 255
    linear = np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)
    xyz = linear @ np.array([[.4124564, .2126729, .0193339],
                             [.3575761, .7151522, .1191920],
                             [.1804375, .0721750, .9503041]])
    v = xyz / [.95047, 1, 1.08883]
    d = 6 / 29
    f = np.where(v > d**3, np.cbrt(v), v/(3*d*d) + 4/29)
    return np.stack((116*f[..., 1]-16, 500*(f[..., 0]-f[..., 1]), 200*(f[..., 1]-f[..., 2])), axis=-1)


def differences(x, y):
    import numpy as np

    require(x.dtype == y.dtype == np.uint8 and x.shape == y.shape and x.ndim == 3 and x.shape[-1] == 3,
            "Expected matching RGB frames")
    delta = np.sqrt(((_lab(x) - _lab(y))**2).sum(axis=-1))
    return dict(rgb_mad=round(float(np.abs(x.astype(np.int16)-y).mean()), 6),
                delta_e76_mean=round(float(delta.mean()), 6),
                delta_e76_p95=round(float(np.percentile(delta, 95)), 6))


def seams(rgb, start, end):
    def edge(i):
        if not 0 < i < len(rgb):
            return None
        return dict(frames=[i-1, i], **differences(rgb[i-1], rgb[i]))

    # With a held first frame, the first internal step often matters more than the cut.
    return dict(entry=edge(start), first_motion=edge(start+1) if end-start > 1 else None, exit=edge(end))


def sheet(path, tracks, labels, start, end):
    from PIL import Image, ImageDraw, ImageFont

    n, h, w, _ = tracks[0].shape
    sample = sorted({max(0, min(n-1, f)) for f in
                     [start-1, start, start+1, start+3, (start+end)//2, end-2, end-1, end]})
    scale = min(320/w, 400/h)
    width, height = max(1, round(w*scale)), max(1, round(h*scale))
    image = Image.new("RGB", (90+(width+8)*len(labels), 48+(height+8)*len(sample)), "#111922")
    pen = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    for i, (frames, label) in enumerate(zip(tracks, labels)):
        x = 90+i*(width+8)
        pen.text((x, 13), label, fill="white", font=font)
        for j, pos in enumerate(sample):
            y = 48+j*(height+8)
            if not i:
                pen.text((12, y+4), f"F{pos:03d}", fill="#b6ead5", font=font)
            image.paste(Image.fromarray(frames[pos]).resize((width, height), Image.Resampling.LANCZOS), (x, y))
    image.save(path)
    return sample


def compare(master, master_pin, candidates, out):
    import numpy as np

    require(2 <= len(candidates) <= 4, "Review needs two to four candidates")
    window = candidates[0][2]["l2"]["windows"]["writeback_window"]
    require(all(r["l2"]["windows"]["writeback_window"] == window for _, _, r in candidates),
            "Use the same writeback window")
    directories = [master, *[p for p, _, _ in candidates]]
    tracks = [io.array(p/"output.rgb.npy") for p in directories]
    n, h, w, channels = tracks[0].shape
    require(all(t.shape == tracks[0].shape for t in tracks), "Frame geometry differs")
    labels = ["Master", *[f"{i+1}. Seed {r['l1']['request']['seed']}" for i, (_, _, r) in enumerate(candidates)]]
    items = [dict(label=label, receipt_sha256=source_pin, seam=seams(rgb, *window))
             for label, source_pin, rgb in zip(labels, [master_pin, *[v[1] for v in candidates]], tracks)]
    pcm = io.array(master/"output.aligned.npy")
    with io.publish(out, *directories) as root:
        indices = sheet(root/"contact.png", tracks, labels, *window)
        raw = root/"review.raw"
        pixels = np.memmap(raw, mode="w+", shape=(n, h, w*len(tracks), channels), dtype=np.uint8)
        try:
            for j, track in enumerate(tracks):
                pixels[:, :, j*w:(j+1)*w] = track
            audio = io.encode(root, pixels, pcm, 12.5, "review.mp4")
            measured = io.readback(root, pixels, pcm, 12.5, audio, "review.mp4")
        finally:
            del pixels
        raw.unlink()
        info = dict(schema="shot-review-1", order=items, writeback_window=window, contact_frames=indices,
                    audio_source="master", colors="sRGB / D65 / CIE76", l5=measured,
                    sheet_sha256=io.sha(root/"contact.png"))
        review_digest = io.write_json(root/"review.json", info)
    return dict(review_sha256=review_digest, order=items)
