import numpy as np

from vodcut.media.captions import CaptionRenderer
from vodcut.media.chunker import chunk_words
from vodcut.models import PILL_PRESETS, WordTimestamp


def test_captions_stay_in_their_band_with_a_purple_pill():
    # tall letters, descenders and punctuation, the stuff most likely to poke out
    text = "QUICK JUMPY GLYPHS, BRO! WHAT? JQ; (OK) extraordinarily good"
    words = [
        WordTimestamp(word=w, start=i * 0.4, end=i * 0.4 + 0.35) for i, w in enumerate(text.split())
    ]
    segments = chunk_words(words)
    assert [w.word.lower() for s in segments for w in s.words] == text.lower().split()
    assert all(len(s.words) <= 3 for s in segments)

    captions = CaptionRenderer(segments, 1080, 1920)
    purple = [int(PILL_PRESETS["purple"][i : i + 2], 16) for i in (1, 3, 5)]

    for seg, segment in enumerate(captions.segments):
        for word in range(len(segment.words)):
            widths = []
            for step in (0, 4, 8):  # start, biggest and end of the pop animation
                img = np.asarray(captions.render_image(seg, word, step)).astype(int)
                rows, cols = np.where(img[..., 3] > 8)
                assert captions.y_offset + rows.min() >= 691
                assert captions.y_offset + rows.max() <= 827
                assert cols.min() > 0 and cols.max() < 1079  # nothing cut off at the sides
                pill = (abs(img[..., :3] - purple) < 6).all(axis=-1) & (img[..., 3] > 200)
                x = np.where(pill.any(axis=0))[0]
                widths.append(x.max() - x.min())
            assert widths[0] < widths[2] < widths[1]  # pops past full size, then settles
