# Demo sample (60 images)

A fixed sample of **original, unmodified** images from the Caltech Camera Traps-20 (CCT20)
`trans_val` split (camera 125, a location not seen in training), so the batch filter and the
dashboard can be tried without downloading the 6 GB dataset. No test-split images are included.

- 40 animal frames (20 colour, 20 IR night) and 20 empty frames (16 colour, 4 IR night).
- `labels.csv`: `file_name`, `image_id`, `split`, `location`, `burst_id`, `label`
  (1 = animal / non-empty, 0 = empty), `is_night`, `file`.
- Made by `scripts/make_sample.py --n-non-empty 40 --n-empty 20` (seed 42).
- CCT20 has no human class: frames showing only people carry the label `empty`.

## Source, licence and attribution
- Dataset: Caltech Camera Traps, LILA BC — https://lila.science/datasets/caltech-camera-traps
- Licence: **Community Data License Agreement – Permissive, Version 1.0**
  (CDLA-Permissive-1.0), full text: https://cdla.dev/permissive-1-0/
- Please cite: Sara Beery, Grant Van Horn, Pietro Perona. *Recognition in Terra Incognita.*
  Proceedings of the 15th European Conference on Computer Vision (ECCV 2018).
