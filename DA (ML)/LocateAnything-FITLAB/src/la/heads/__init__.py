"""C3: coordinate heads on top of the frozen PBD backbone.

`coord_head` holds the intra-block dependency head (x1 -> y1 -> x2 -> y2 with sub-bin
offsets), `features` turns teacher-forced MTP forwards into training records, `metrics`
scores decoded boxes against the boxes still to be emitted (pure Python).
"""
