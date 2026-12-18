## Dataset

This project detects one object class, `lip_product`, which includes
lipsticks and lip glosses.

I collected my own phone photos for training, validation, and testing.
The photos include scenes with one lip product, multiple lip products
in the same image, and no lip products. The test set contains 80 of
my own photos, including five background images. Background images
help evaluate whether the detector predicts boxes on unrelated objects.

For additional training data, I selected 143 images and their bounding-box
annotations from the training split of ElmoData's Lipstick Dataset v1
on Roboflow Universe. 
In this project, class ID `0` is named `lip_product`.

Source: [ElmoData — Lipstick Dataset v1](https://universe.roboflow.com/elmodata/lipstick-dataset/dataset/1)  
License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

| Split | My photos | ElmoData | Total |
|---|---:|---:|---:|
| Train | 15 | 143 | 158 |
| Validation | 26 | 0 | 26 |
| Test | 80 | 0 | 80 |
