"""Class labels of the eong/20k-Album-Covers-within-20-Genres dataset.

The order matches the dataset's ``ClassLabel`` feature; ``data.load_splits``
asserts this at load time so the two can never drift apart silently.
"""

GENRES: list[str] = [
    "Blues", "Classical", "Country", "DeathMetal", "DoomMetal",
    "DrumNBass", "Electronic", "Folk", "Grime", "HeavyMetal",
    "HipHop", "Jazz", "LoFi", "Pop", "PsychedelicRock",
    "Punk", "Reggae", "Rock", "Soul", "Techno",
]  # fmt: skip
