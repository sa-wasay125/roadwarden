# Second opinion from a vision-language model: held-out results

Real photos of Indian traffic ([EdgeVision](https://data.mendeley.com/datasets/j82bnw7gsr/1), CC BY 4.0). Model: Qwen3-VL-2B-Instruct (Apache-2.0), run locally on a 4-core CPU, not fine-tuned. Its cut-offs were set on separate development photos. About 2.6 s per question.

## Triple riding

20 bikes with three or more people, 50 with one or two.

| System | Triple riding found | False alarms |
|---|---|---|
| Rider counter alone | 6 of 20 (30%) | 9 of 50 |
| VLM alone | 14 of 20 (70%) | 8 of 50 |
| Counter + second opinion | 14 of 20 (70%) | 13 of 50 |

Recall gain from the second opinion: 95% CI +20% to +60%. The detector found no motorcycle at all in 12 of 70 photos; the VLM is never asked about those, and 5 of them were real triple riding.

The VLM disagreed with 5 of the counter's 9 false alarms and with 0 of its 6 correct finds. Reviewers see that note; no case is removed because of it.

Smaller pictures (the same crops shrunk, as on a distant camera), VLM alone:

| Height of bike + riders | Found | False alarms |
|---|---|---|
| 120 px | 13 of 20 | 1 of 50 |
| 80 px | 9 of 20 | 3 of 50 |

## Helmets

The classifier was unsure (confidence under 96%) on 35 of 399 head crops. Only those go to the VLM.

| | Classifier | With second opinion |
|---|---|---|
| Accuracy on the unsure crops | 71.4% | 77.1% |
| Accuracy on all crops | 96.5% | 97.0% |

Change on all crops: 95% CI -1.2% to +2.3% (resampling photos). That interval includes zero, so the second opinion is **off for helmets** by default.

## Limits

- Single photos, mostly closer and sharper than a junction camera. Video accuracy still has to be measured.
- A small test set, so the intervals are wide.
- Bikes were labelled by one person from the picture; unclear ones were left out, so these are the clearer cases.
- The photos are public. The VLM may have seen some of them in training, though not these labels.

Reproduce: `python scripts/vlm_benchmark.py`
