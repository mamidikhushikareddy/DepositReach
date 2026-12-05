# Dataset

The first `dvc repro` automatically downloads the public Kaggle Bank Marketing dataset into `data/download/` and places the selected CSV at `data/source/bank-full.csv`. DVC tracks that downloaded source as an ingestion-stage output. To refresh the Kaggle copy, set `data_ingestion.refresh_dataset: true` in `params.yaml` and run `dvc repro`.
