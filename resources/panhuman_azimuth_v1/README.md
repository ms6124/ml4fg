Label and feature tables from Pan-human Azimuth (Sarkar et al. 2026), copied unchanged from
`panhumanpy` 1.0.0 on PyPI (MIT licence), `src/panhumanpy/_tools/v1/`:

- `cell_ontology_map.csv`: every Azimuth label, its Cell Ontology term and match type
- `panhuman_annotate_fine.csv`: full hierarchy path of each label (`Neuron|Neuron of retina|...`)
- `inference_feature_panel.txt`: the 5,055 genes the model takes as input

Used only by `scripts/16_azimuth_labels.py`; the model itself is not run.
