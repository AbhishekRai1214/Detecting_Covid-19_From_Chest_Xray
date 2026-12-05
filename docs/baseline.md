# Compact CNN baseline

The recorded run used the public COVID-19 Radiography Database with at most 1,250 images sampled per source category. The run used seed 42, 96 × 96 RGB input, batch size 64, and a 12-epoch budget on CPU with TensorFlow 2.22. The trainer dropped 10 byte-identical files before splitting. Epoch 12 had the lowest validation loss (0.266) and supplied the exported checkpoint.

| Split | COVID | Non-COVID | Total |
| --- | ---: | ---: | ---: |
| Train | 872 | 2,621 | 3,493 |
| Validation | 187 | 561 | 748 |
| Test | 187 | 562 | 749 |

The table below uses test data. The top-scoring class determines each prediction.

| Metric | Result |
| --- | ---: |
| Accuracy | 90.0% |
| Balanced accuracy | 89.6% |
| COVID precision | 75.5% |
| COVID recall | 88.8% |
| COVID F1 | 0.816 |
| Specificity | 90.4% |
| ROC AUC | 0.959 |
| Average precision | 0.892 |

| Dataset label | Predicted non-COVID | Predicted COVID |
| --- | ---: | ---: |
| Non-COVID | 508 | 54 |
| COVID | 21 | 166 |

The model missed 21 of 187 COVID-labeled test images and returned COVID for 54 non-COVID images. An exploratory six-epoch run on the same split reached 72.8% accuracy and 28.3% COVID recall. The longer run used the trainer's default epoch budget. Both runs used the same public collection, with model selection within each run based on validation loss.

This is a retrospective image-level benchmark. Byte-identical files were removed. Patient-level overlap and source differences remain possible, and the model has no clinical or external-site validation. The reported accuracy applies to this test set.

In the browser demo, the model assigned a 95.3% COVID score to the 2017 reference radiograph. This false positive illustrates why a high score on an image from another source can be misleading. [Reference image with date](https://commons.wikimedia.org/wiki/File:Normal_posteroanterior_(PA)_chest_radiograph_(X-ray).jpg)

[Dataset and publications](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)
