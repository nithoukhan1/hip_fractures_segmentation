# PENGWIN X-ray: check of the Kaggle copy (2027-01-01)

Kaggle dataset `anaklusm0s/xray-pengwin`, checked with `scripts/check_pengwin_kaggle_copy.py` against the official Zenodo train.zip (record 10913196). Full JSON: PC `results\_inbox\filed\pengwin_copy_check.json`.

**Verdict: COPY VERIFIED.**

| Check | Result |
|---|---|
| Files | 100,000 in `train` (50,000 images, 50,000 labels) + 1,000 in `Single example` |
| Pairing | every image has its label |
| CTs | 100, each with views 0000-0499 |
| Format (400 sampled) | 448×448; images float32 raw intensity (3.8e-13 to 181.9); labels uint32 |
| Names against official zip | 100,000 of 100,000 identical, none missing or extra |
| Byte sizes against official | 0 of 100,000 differ |
| CRC-32 against official | 0 of 2,000 random files differ |

**Label facts (400 sampled labels):**
- Bit 0 is never set. Fragments use bits 1-10 (sacrum), 11-20 (left hip bone), 21-30 (right hip bone); bit k of a bone = fragment k of that bone.
- Bits seen: sacrum 1-4, left hip 11-16, right hip 21-24.
- Fragments per image: median 5, maximum 9.
- **20.2% of bone pixels carry two or more fragment bits (overlap).**

**Licence:** Kaggle shows Apache 2.0; the official licence is CC BY 4.0. Cite the Zenodo record and the challenge paper (doi 10.1109/tmi.2025.3650126).
