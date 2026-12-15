"""Variable-length clips as one padded `(batch, frames, ...)` array plus their lengths, the helpers' batch layout."""

from typing import List, Sequence, Tuple, Union

import numpy as np


def pad_clips(clips: Sequence[np.ndarray], num_frames: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Stack `(frames, ...)` clips into `(batch, max(num_frames, longest), ...)` float32, each repeating its last frame.

    >>> padded, lengths = pad_clips([np.zeros((2, 3)), np.ones((1, 3))])
    >>> padded.shape, lengths.tolist(), padded[1, :, 0].tolist()
    ((2, 2, 3), [2, 1], [1.0, 1.0])
    """
    lengths = np.array([len(clip) for clip in clips], dtype=np.int32)
    num_frames = max(num_frames, int(lengths.max()))
    padded = np.empty((len(clips), num_frames, *np.shape(clips[0])[1:]), dtype=np.float32)
    for row, clip, n in zip(padded, clips, lengths):
        row[:n], row[n:] = clip, clip[-1]
    return padded, lengths


def unpad(padded: np.ndarray, lengths: Union[Sequence[int], np.ndarray]) -> List[np.ndarray]:
    """Each row's first `lengths` frames, as views of `padded`.

    >>> [clip.shape for clip in unpad(np.zeros((2, 4, 3)), [4, 1])]
    [(4, 3), (1, 3)]
    """
    return [row[:n] for row, n in zip(padded, lengths)]
