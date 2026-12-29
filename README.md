# Explainable machine learning for drought preparedness in Somaliland

Code, item wording and results for:

> Suhayb Abdirashid Osman and Yogi Tri Prasetyo. *Explainable Machine Learning for Predicting the Perceived Effectiveness of Drought Preparedness in Somaliland Using Extended Protection Motivation Theory.* MSIE 2027.

The study predicts whether a respondent rates drought preparedness measures as effective (High) or not (Not high) from six constructs measured in a survey of 254 Somaliland residents. It compares random forest (RF), support vector machine (SVM) and artificial neural network (ANN) classifiers, with logistic regression (LR) as a linear reference, and explains the predictions with SHAP.

## Contents

| Path | What it is |
|---|---|
| `ML_comparison/drought_ml_comparison.py` | Main analysis: RF, SVM and ANN over 30 splits, other split ratios, ANNs trained on one construct, SHAP |
| `ML_comparison/revision_checks.py` | Additional analyses: LR, other outcome definitions, models without behavioral intention, SHAP shares |
| `ML_comparison/requirements.txt` | Package versions used (Python 3.11.4) |
| `item_wording.csv` | Wording, answer options and codes of all 41 items |
| `drought questionnaire.docx` | The questionnaire, which the code reads |
| `results/` | Results of every split and the summary tables |

## Data

The survey answers are not in this repository. They were collected for Benito et al. (2025) and are available on request from the corresponding author of that study: https://doi.org/10.3390/su17020668

The code expects them in this folder as `Book2.xlsx`, with one row per respondent (254) and one column per item (41). Answers are coded 1 to 5 in the order of the answer options in `item_wording.csv`.

Two more files are optional:

- `F_effecting_D_SEM.pdf`, the open-access PDF of Benito et al. (2025), is needed only for the demographics table.
- `Drought LAST RESULT.xlsx`, the SmartPLS output of that study, is needed only for `--stage check`.

## Run

From this folder:

```
pip install -r ML_comparison/requirements.txt

python ML_comparison/drought_ml_comparison.py --stage run
python ML_comparison/drought_ml_comparison.py --stage tables
python ML_comparison/drought_ml_comparison.py --stage figures

python ML_comparison/revision_checks.py run
python ML_comparison/revision_checks.py tables
python ML_comparison/revision_checks.py figure
```

The first `run` fits 540 tasks and took about 55 minutes on 22 parallel workers. The second took about 50 minutes on two cores. Both save each finished fit, so they can be stopped and restarted. New output goes to `ML_comparison/outputs/`.

## Results

| File | Content | In the paper |
|---|---|---|
| `per_split.csv` | Metrics, tuned settings and SHAP shares of every run (8 analyses, 4 models, 30 splits) | basis of Tables 3 to 5 |
| `performance.csv` | Mean and SD of every metric | Tables 3 and 4 |
| `shap_shares.csv` | SHAP share of each construct, how often it ranked first, in the top two and in the top three, Kendall's W | Tables 4 and 5, Section 3.3 |
| `shap_rf_mean_abs.csv` | Mean absolute SHAP values in RF | Table 5 |
| `single_construct_ann.csv` | Accuracy of an ANN trained on one construct | Table 5 |
| `paired_tests.csv` | Corrected resampled t-tests on weighted F1 | Sections 3.1 and 3.2 |
| `split_ratios.csv` | 70:30, 80:20 and 90:10 splits | Section 3.2 |
| `fixed_items.csv` | Fixed item set instead of item screening | Section 3.2 |
| `hyperparameters.csv` | Tuning grids and the settings chosen most often | Section 3.1 |

The `scenario` column uses these names:

| Name | Analysis |
|---|---|
| `main` | High if the mean of PE3 to PE7 is at least 4.0 |
| `cut36`, `cut38`, `cut42`, `cut44` | Cut-off of 3.6, 3.8, 4.2 or 4.4 instead of 4.0 |
| `pe17` | Outcome from all seven PE items |
| `pe12` | Outcome from PE1 and PE2 |
| `nobi` | Main outcome, without behavioral intention among the predictors |

## Coding

- In `Book2.xlsx`, 1 is the first answer option, for example "Strongly agree". The code reverses every item once (6 − x), so higher scores mean stronger agreement.
- The seven threat appraisal columns are all headed `TA1` in the file. The code renames them TA1 to TA7 by position.
- Two "Not sure/not applicable" answers to DA2 are treated as missing and replaced by the median of the training set.
- Respondents with identical answers always stay on the same side of a split.

## Citation

Please cite the paper above if you use the code or the results. The survey is described in:

> Benito OP, Ahmed NI, Prasetyo YT, Cahigas MML, Nadlifatin R. Factors affecting the drought preparedness in Somaliland. *Sustainability*. 2025;17(2):668. https://doi.org/10.3390/su17020668
