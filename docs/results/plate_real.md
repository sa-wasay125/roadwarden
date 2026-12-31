# Plate reading: real Indian plates, one photo each

110 plates from the validation and test photos of the IURS number-plate dataset (CC BY 4.0). They are the upright copies a
person can read; mirrored, sideways and unreadable copies were left out. The text was typed in by eye, once, without a
second check.

| Reader | Right | Wrong | Unread |
|---|---|---|---|
| PlateNet (default) | **84** | 1 | 25 |
| EasyOCR (before) | **29** | 13 | 68 |

The whole system on one photo each: our detector finds the plate, the reader reads it, and the vote accepts or refuses it.
These photos are close-ups. One rule was added after looking at them: the letters O and I are taken as 0 and 1 where only a digit
is allowed (59 right without it), so the result is slightly optimistic. On video a plate needs several frames that agree, so wrong plates should be rarer, but
that has not been measured on real clips yet. The dataset is mostly from Gujarat (GJ) and grayscale, so other states'
plates may read better or worse. PlateNet has room for 10 characters: it leaves 11-character plates (three series letters) unread.

PlateNet is `cct-xs-v2-global-model` from [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr), MIT, not
fine-tuned. The authors don't list its training photos, so some of these vehicles might be among them. The plate list is not published, because it
names real vehicles. Reproduce with your own list: `python scripts/plate_real_benchmark.py`.
