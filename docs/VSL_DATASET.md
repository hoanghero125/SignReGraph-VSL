# The VSL-100 dataset

The dataset is private. This page documents how it was prepared so the reported numbers can be interpreted.

## Composition

14,817 clips of 100 isolated signs, mostly 2 to 5 seconds long. It merges two collections with **no sign in common**:

| Collection | Signs | Clips | Recording |
|---|---|---|---|
| A | 48 | 8,125 | 11 signers, 480p to 1080p, 20 to 30 fps |
| B | 52 | 6,692 | about 36 signers, phone video (mostly 1080p) and 720p webcam video |

Because each sign belongs to one collection, a model could use recording style as a hint. Results should be read per
collection as well as overall.

## Cleaning

| Reason for removal | Clips |
|---|---|
| Byte-identical copy of another clip | 700 |
| Same video filed under two signs; the wrong copy was removed after viewing | 31 |
| Signer unknown, so the clip could not be assigned to a split safely | 30 |
| File name contradicts the folder label | 4 |
| Empty file | 4 |
| **Kept** | **14,048** |

Clips were also screened with a classifier trained on the *other* signers' clips. It is used only to choose clips for
manual viewing: the disagreements viewed so far were valid variations, so none was removed on the classifier's word.

## Split

Signers are disjoint: nobody appears in more than one split. Every sign is present in every split.

| Split | Clips | Signers |
|---|---|---|
| Train | 10,271 | 36 |
| Validation | 1,215 | 4 |
| Test | 2,562 | 7 |

Validation is used to select models. Test is reserved for the final measurement.

## Known issues

- Signer identity comes from file names. One person recorded under two names would not be detected.
- Some webcam clips end before the sign is complete.
- There is no "not a sign" class.
- Labels have not been reviewed by a VSL expert.
