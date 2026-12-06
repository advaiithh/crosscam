# Footage used by CrossCam

The video files are not committed (see `.gitignore`). `python -m scripts.download_videos` fetches them.

| Site | Source | Licence / terms |
|---|---|---|
| **store** (Counter Cam, Aisle Cam) | *Shoplifting Dataset (2022)*, CV Laboratory, MNNIT Allahabad (Mohd. Aquib Ansari, Dushyant Kumar Singh). Mendeley Data, doi:[10.17632/r3yjf35hzr](https://doi.org/10.17632/r3yjf35hzr). Staged by volunteers in a lab. | CC BY 4.0 |
| **campus** (3 cameras) | EPFL CVLab *Multi-camera pedestrian videos*, sequence `campus4`. F. Fleuret, J. Berclaz, R. Lengagne, P. Fua, "Multi-Camera People Tracking with a Probabilistic Occupancy Map", IEEE TPAMI 2008. [Page](https://www.epfl.ch/labs/cvlab/data-pom-index-php) | Research use, cite the paper |
| **terrace** (4 cameras) | Same EPFL dataset, sequence `terrace1`. | Research use, cite the paper |

`scripts/prepare_videos.py` stitches chosen MNNIT clips into two continuous camera recordings and turns the
dataset's *Shoplifting* labels into timed theft incidents (standing in for an anti-theft gate alarm).
