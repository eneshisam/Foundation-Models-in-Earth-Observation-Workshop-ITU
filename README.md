# Foundation Models in Earth Observation: hands-on notebooks

Hands-on notebooks from the **Foundation Models in Earth Observation** workshop
(Department of Geomatics Engineering, Istanbul Technical University, 3 December 2026).

The workshop shows two ways of using a pre-trained geospatial foundation model, on two different tasks:

| | Notebook | Foundation model | Task | Open |
|---|---|---|---|---|
| 1 | **Crop parcel classification** | AlphaEarth Foundations: annual satellite embeddings | Classify crop types per field parcel with a Random Forest | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/YOUR-REPO/blob/main/AlphaEarth_Crop_Parcel_Classification.ipynb) |
| 2 | **Earthquake damage in Türkiye** | Changen2 (ChangeStar, ViT-B) | Map building damage from before/after images, zero-shot and fine-tuned | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/YOUR-REPO/blob/main/Changen2_Turkiye_Earthquake_Foundation_Models_in_Earth_Observation_Workshop.ipynb) |

**The idea behind the pairing.** In notebook 1 the foundation model produces *features* (embeddings) and you train a small, classical
classifier on top. In notebook 2 the foundation model is a full change detector that you first use *as it is* (zero-shot)
and then adapt with a few hundred labelled examples (fine-tuning). Together they cover the two most common ways of
using these models.

---

## Repository contents

```
├── AlphaEarth_Crop_Parcel_Classification.ipynb
├── Changen2_Turkiye_Earthquake_Foundation_Models_in_Earth_Observation_Workshop.ipynb
├── my_parcels.geojson                      # labelled crop parcels used in notebook 1
├── AlphaEarth_Embeddings_Intro.pptx        # introductory slides (optional)
├── LICENSE
└── README.md
```

---

## Before you start

| | Notebook 1: crops | Notebook 2: earthquake |
|---|---|---|
| Google account | yes | yes (to open Colab) |
| Earth Engine project | **yes**: a Google Cloud project with the Earth Engine API enabled. Free for non-commercial use. Register at <https://code.earthengine.google.com/register> | no |
| GPU | not needed | **recommended**: *Runtime ▸ Change runtime type ▸ T4 GPU*. Without a GPU it runs in a smaller "demo mode" |
| Downloads | none, apart from the parcel file | about 450 MB dataset and 400 MB model weights, downloaded automatically from Hugging Face |

For notebook 1, paste your Cloud project ID into the `PROJECT_ID` line of the first code cell.
Everything runs in Google Colab, so nothing needs to be installed on your computer.

---

## Notebook 1: Crop parcel classification with AlphaEarth embeddings

**Scenario.** An agriculture office knows the crop for some of its parcels from field visits. A yield team and a climate team
need a crop type for *every* parcel. We train a model on the known parcels, check how reliable it is, and predict the rest.
The notebook covers crop type classification only.

**AlphaEarth Satellite Embeddings.** One 64-band image per year; each 10 m pixel holds a learned summary of that
year's optical, radar and thermal observations. No cloud masking or feature engineering is needed.

**Steps**

1. Load field parcels with crop labels.
2. Explore the 64 embedding bands.
3. Average the embeddings inside each parcel, after shrinking it 15 m inwards to drop mixed edge pixels.
4. Split into *known* (70% train, 30% validation) and *unknown* parcels.
5. Train `ee.Classifier.smileRandomForest` in Earth Engine.
6. Validate with a confusion matrix, overall accuracy and F1 per class.
7. Predict the unknown parcels, map them and total the crop areas.
8. Look at feature importance: which embedding axes the model relies on.

**Data.** `my_parcels.geojson` is a 15 × 15 km window around Dronten, Flevoland (the Netherlands), taken from the **BRP Gewaspercelen 2024**
(farmer-declared crops, translated into English classes: winter wheat, spring barley, potato, sugar beet, onion, maize, grassland).
The notebook downloads this file from the repository automatically.

**Use your own parcels.** Any polygon file (GeoJSON, Shapefile or GeoPackage) with a crop-name column works. Upload it to Colab, then set
`OWN_PARCELS_PATH` and `OWN_LABEL_FIELD` in Step 1. Set `YEAR` to the crop season of your labels.
To rebuild the Dutch file for another area or year, set `MAKE_BRP_FILE = True` and change `BRP_BBOX` or `BRP_YEAR`.
The first run downloads the national file (0.5 to 3 GB, depending on the year).

---

## Notebook 2: Earthquake damage in Türkiye with Changen2

**Scenario.** On 6 February 2023 two earthquakes (Mw 7.8 and 7.5) struck south-east Türkiye. We use a remote-sensing
foundation model to map building damage from before/after satellite images.

**Changen2.** A generative model that learned how landscapes change and then produced millions of realistic before/after image
pairs with perfect labels. A change detector, **ChangeStar** (a ViT encoder of about 89 M parameters plus a decoder of about 10 M),
was pre-trained on that synthetic data. Weights: `EVER-Z/Changen2-ChangeStar1x256` on Hugging Face.

**Main session (about 35 minutes)**

| Step | What happens |
|---|---|
| 0 | Setup |
| 1 | Look at the data: before/after images and damage labels from KATE-CD, and how little of each image is damaged |
| 2 | Download the model weights and look inside them (layers, filters, weight distribution, positional embeddings) |
| 3 | **Zero-shot**: run the model with no training on the same showcase images |
| 4 | **Real disaster scenes** in Antakya: a known total collapse (Rönesans Rezidans) and a change-hotspot scan of a 2 × 2 km block |

**Bonus (optional, about 15 minutes on a T4 GPU): fine-tuning.** Freeze the encoder and train only the decoder and change head on the KATE-CD
training labels, then compare zero-shot and fine-tuned results, first on the showcase images and then on unseen test images and the Antakya scenes.

**Data**

- **KATE-CD** (Kahramanmaraş Türkiye Earthquake Change Detection dataset): 486 pairs of 512 × 512 px Maxar images (0.3 to 0.5 m)
  with hand-drawn damage masks, from seven provinces. Hugging Face: `CSCRS/kate-cd`.
- **Maxar Open Data Program** imagery of Antakya (before: 22 Dec 2022, after: 11 Feb 2023), streamed from AWS in Section 4.

**Things to look for.** The model detects *change*, not *damage*. Zero-shot, it also flags tents, cleared rubble, vehicles and buildings that
lean because the after image was taken at a steep angle. The fine-tuning bonus shows how a few hundred labels teach it the difference.

---

## Things to keep in mind

- **AlphaEarth is annual.** Each layer summarises a calendar year, so it does not support in-season mapping. The Earth Engine catalog currently lists 2017 to 2024; check the
  [catalog page](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) for newer years.
- **Embedding bands are not physical variables.** A single axis (for example `A17`) has no meaning on its own; use all 64 together.
- **Labels matter.** Wrong or unbalanced labels give a confident but wrong map, in both notebooks.
- **Changen2 results depend on the viewing angle.** The Antakya "after" image is a steep 34° off-nadir, so expect false alarms along building edges.

---

## Data sources and licences

| Data / model | Provider | Licence |
|---|---|---|
| AlphaEarth Foundations Satellite Embedding (`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`) | Google, Google DeepMind | CC BY 4.0 |
| BRP Gewaspercelen | RVO, via PDOK | CC0 |
| Changen2 ChangeStar weights | Zheng et al. | CC BY-NC-SA 4.0 (non-commercial) |
| Maxar Open Data imagery | Maxar Open Data Program | CC BY-NC 4.0 (non-commercial) |
| KATE-CD | CSCRS | No licence stated on the Hugging Face page; check the dataset's [GitHub repository](https://github.com/cscrs/kate-cd) before reuse |
| USDA Cropland Data Layer and Crop Sequence Boundaries (optional US route in notebook 1) | USDA NASS | Public domain |

*The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind.*

**Non-commercial use.** Notebook 2 depends on model weights and imagery that are licensed for non-commercial use only. The code in this repository is released under
the licence in [`LICENSE`](LICENSE), but that does not change the terms of the data and weights it downloads. For commercial work, check each licence above first.

---

## References

- Brown, C. F., Kazmierski, M. R., Pasquarella, V. J., et al. (2025). *AlphaEarth Foundations: An embedding field model for accurate and efficient global mapping from sparse label data.* arXiv:2507.22291.
- Zheng, Z., Ermon, S., Kim, D., Zhang, L., Zhong, Y. (2024). *Changen2: Multi-Temporal Remote Sensing Generative Change Foundation Model.* IEEE TPAMI. Code: <https://github.com/Z-Zheng/pytorch-change-models>
- KATE-CD dataset: <https://huggingface.co/datasets/CSCRS/kate-cd>. Associated paper: *Earthquake Damage Assessment with SAMCD: A Change Detection Approach for VHR Images* (Journal of Applied Remote Sensing).
- Maxar Open Data Program: <https://registry.opendata.aws/maxar-open-data>
- RVO / PDOK: [Basisregistratie Gewaspercelen (BRP)](https://www.pdok.nl/introductie/-/article/basisregistratie-gewaspercelen-brp-).

---

## Contact and collaboration

**Enes Hisam**: Earth Observation Technical Lead, and PhD candidate in Geomatics Engineering at ITU.

Have you run the notebooks on your own region, crops or disaster event? Open an **Issue** in this repository to share your results or questions.
We would like to bring results from several regions together into a joint study.

## How to cite

If you use these materials, please cite the repository (DOI to be added after the Zenodo release) and the papers above.
