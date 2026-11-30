# Sources: mot17-v1

[MOT17](https://motchallenge.net/data/MOT17/) (MOTChallenge), training sequences 02, 04 and
09 with their ground-truth tracks (`gt/gt.txt`). Licence: CC BY-NC-SA 3.0. Used here for
evaluation only; frames and labels are downloaded by `scripts/get-mot17.sh` and never
committed.

> Milan, A., Leal-Taixé, L., Reid, I., Roth, S., Schindler, K. *MOT16: A Benchmark for
> Multi-Object Tracking.* arXiv:1603.00831, 2016.

The three detector variants of each sequence (DPM, FRCNN, SDP) share the same frames and
labels; the FRCNN copy is used.
