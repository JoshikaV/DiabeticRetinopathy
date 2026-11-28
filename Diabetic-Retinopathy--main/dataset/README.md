# Dataset placement

Datasets are not included in this repository. Obtain them through their official sources and follow their terms.

For APTOS 2019 training, place files here:

```text
dataset/aptos2019/train.csv
dataset/aptos2019/images/<image-id>.png
```

The CSV must contain `id` and `diagnosis` columns. For optional MESSIDOR external validation, use `dataset/messidor/` and keep it separate from training data. Never commit the datasets or patient-identifiable images.
