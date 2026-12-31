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

All clips were then screened with a classifier trained on the *other* signers' clips, which agreed with 97.5% of the
labels. It was used only to choose what to view: one clip from each of the 16 signer-and-sign groups with the strongest
disagreement. This led to a second pass, applied to **training clips only**:

| Change | Clips |
|---|---|
| Relabelled from *Thức dậy* to *Thức ăn*; file names and a viewed clip agree | 5 |
| Removed: almost no hand movement (automatic rule, partly viewed) | 30 |
| Removed: one signer's *Sử dụng*, which does not match the other signers | 5 |

Validation and test clips were left untouched by this pass. The cross-validation clips are the cleaned ones.
Recipe A was trained before it, recipe B after it.

## Split

Signers are disjoint: nobody appears in more than one split. Every sign is present in every split.

| Split | Clips | Signers |
|---|---|---|
| Train | 10,271 (10,236 after the second pass) | 36 |
| Validation | 1,215 | 4 |
| Test | 2,562 | 7 |

Validation turned out to be too easy to compare models (2 or 3 errors in 1,215 clips for every fused model). Models were
therefore compared by 3-fold cross-validation over the 40 train and validation signers. Test was scored once, afterwards.

## Second source: VieSign-10K (VSL-124)

[VieSign-10K](https://zenodo.org/records/23610105) (CC BY 4.0) is a public collection of about 10,500 Vietnamese sign
videos. 569 clips were selected by label, and only their keypoints were used:

| | Signs | Train clips | Held-out clips |
|---|---|---|---|
| Signs already in VSL-100 | 47 | 264 | 61 |
| New signs | 24 | 191 | 53 |

- Held-out clips come from 5 signers of the benchmark's own test group. None of them is an identified training signer.
  14 training clips have no signer label, so overlap through those cannot be excluded.
- One new sign, *Giấy*, has no held-out clip.
- Labels are matched by word. *Giúp đỡ* in VieSign-10K was mapped to *Giúp*; the 100-sign model already reads 24 of its
  26 clips that way.
- Many words are signed differently in the two sources. A label can therefore cover several variants.
- Training repeats scarce clips: known signs up to 8 times (at most 40 clips per sign), new signs up to about 60.
- New signs: công an, vợ, chồng, bố, mẹ, con đẻ, con nuôi, ông nội, bà nội, họ hàng, trẻ, giấy, viết, đọc, điện thoại, hỏi,
  trả lời, đúng, sai, hiểu, không hiểu, năm, chết, đám cưới.

## Known issues

- Signer identity comes from file names. One person recorded under two names would not be detected.
- Some webcam clips end before the sign is complete.
- There is no "not a sign" class.
- Labels have not been reviewed by a VSL expert.
