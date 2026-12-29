# Second opinion from a vision-language model: held-out results

Real photos of Indian traffic ([EdgeVision](https://data.mendeley.com/datasets/j82bnw7gsr/1), CC BY 4.0). Model: Qwen3-VL-2B-Instruct (Apache-2.0), run locally on a 4-core CPU, not fine-tuned. Its cut-offs were set on separate development photos. About 3.5 s per question.

## Triple riding

20 bikes with three or more people, 50 with one or two.

| System | Triple riding found | False alarms |
|---|---|---|
| Rider counter alone | 7 of 20 (35%) | 9 of 50 |
| VLM alone | 16 of 20 (80%) | 10 of 50 |
| Counter + second opinion | 16 of 20 (80%) | 14 of 50 |

Recall gain from the second opinion: 95% CI +25% to +65%. The detector found no motorcycle at all in 3 of 70 photos; the VLM is never asked about those, and 2 of them were real triple riding.

The VLM disagreed with 4 of the counter's 9 false alarms and with 0 of its 7 correct finds. Reviewers see that note; no case is removed because of it.

Smaller pictures (the same crops shrunk, as on a distant camera), VLM alone:

| Height of bike + riders | Found | False alarms |
|---|---|---|
| 120 px | 15 of 20 | 5 of 50 |
| 80 px | 10 of 20 | 2 of 50 |

## Helmets

The classifier was unsure (confidence under 96%) on 60 of 399 head crops. Only those go to the VLM.

| | Classifier | With second opinion |
|---|---|---|
| Accuracy on the unsure crops | 81.7% | 76.7% |
| Accuracy on all crops | 96.2% | 95.5% |

Change on all crops: 95% CI -3.0% to +1.5% (resampling photos). That interval includes zero, so the second opinion is **off for helmets** by default.

## Limits

- Single photos, mostly closer and sharper than a junction camera. Video accuracy still has to be measured.
- A small test set, so the intervals are wide.
- Bikes were labelled by one person from the picture; unclear ones were left out, so these are the clearer cases.
- The photos are public. The VLM may have seen some of them in training, though not these labels.

Reproduce: `python scripts/vlm_benchmark.py`
