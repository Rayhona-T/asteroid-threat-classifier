# Asteroid Threat Classifier

An educational Streamlit application for exploring a saved machine-learning classifier of NASA's potentially hazardous asteroid (PHA) labels. The application loads the supplied model and static dataset; it does not retrain the model or request live NASA data.

> **Important:** A PHA classification is not a prediction of an Earth impact. The model score describes the classifier's estimate for the dataset's PHA label, not a physical collision probability.

## Project overview

This project combines a historical Near-Earth Object observation dataset with an exported Random Forest pipeline. It provides a simulator for inspecting model predictions, an observatory for reviewing the saved evaluation results, and project notes about the data and methodology.

The application is intended for education and research exploration. It is not an operational warning system, an official NASA assessment, or an orbital simulation.

## Key features

- **Mission Control:** dataset summary and a concise view of the saved model's test metrics.
- **Threat Simulator:** interactive predictions using the exported classifier, its saved feature order, and its saved classification threshold.
- **Conceptual 3D scene:** diameter, velocity, absolute magnitude, and miss distance affect separate visualization parameters; these mappings are not model inputs.
- **Model Observatory:** held-out metrics, threshold comparison, grouped cross-validation comparison, confusion counts, and permutation importance.
- **About the Mission:** data provenance, features, validation strategy, threshold rationale, and limitations.
- Local model, metadata, evaluation results, and dataset validation at application startup.

## Application screenshots

Screenshots are not included in the repository. Capture these views manually and replace the placeholders:

> **Screenshot placeholder - Mission Control (desktop)**

> **Screenshot placeholder - Threat Simulator (desktop, scene and prediction panel)**

> **Screenshot placeholder - Model Observatory (desktop)**

> **Screenshot placeholder - About the Mission (desktop)**

> **Screenshot placeholder - Threat Simulator (mobile)**

## Technology stack

- Python 3.13.17 in the verified Windows environment
- Streamlit 1.68.0
- Pandas 2.2.3 and NumPy 2.4.6
- scikit-learn 1.6.1 and Joblib 1.6.0
- SciPy 1.18.1 (installed as a dependency in the verified environment)
- Streamlit Components v2, Three.js, TypeScript, Vite, and Node.js 24.14.1 for frontend development
- Python `unittest` and Node's built-in test runner

The root `requirements.txt` pins the direct Python application dependencies and installs the local scene component in editable mode. Python 3.13.17 is the version verified for this project; a broader Python support matrix is not declared.

## Project architecture

1. `app.py` validates the feature configuration, metadata, static CSV, exported model, and saved evaluation data before rendering the application.
2. The simulator sends the four raw feature values to the model service in the saved order. The service extracts the probability for class label `1` using the fitted classifier's `classes_` and applies the saved threshold.
3. Visualization parameters are calculated separately and sent to the local Streamlit component. They do not replace or alter classifier inputs.
4. The component updates its existing Three.js scene as visualization values change. The simulator is a conceptual view of parameter influence, not an orbit or impact-risk calculation.
5. Mission Control reads dataset statistics from `data/asteroids.csv`. The Observatory reads persisted metrics and permutation-importance results; it does not retrain models.

## Dataset source and collection methodology

The training notebook collects near-Earth-object observations from NASA's [Near Earth Object Web Service (NeoWs)](https://api.nasa.gov/). It requests consecutive, non-overlapping seven-day windows from **January 1, 2024 through December 31, 2025**, converts close-approach records into observation rows, and removes exact repeated asteroid/date keys.

The checked-in static dataset contains:

- **3,684 observation rows** for **2,945 unique asteroids**
- **615 asteroids** with multiple observations
- **395 PHA-labelled** and **3,289 Non-PHA-labelled** observation rows
- Date coverage from **2024-01-01 through 2025-12-31**
- No duplicate `(asteroid_id, close_approach_date_full)` keys, inconsistent per-asteroid labels, or missing values in the four model features

Each row represents an observation, not a unique asteroid or an impact event. The target is NASA's `is_potentially_hazardous_asteroid` label attached to an asteroid; it does not record whether an impact occurred. The notebook reads its NASA API key from Google Colab Secrets. The application uses the checked-in CSV and does not require an API key or connect to NASA.

## Data preprocessing and leakage prevention

The notebook converts numeric columns to numeric types, parses close-approach dates, and removes exact duplicate asteroid/date observations. The exported application dataset has finite values for all four model features. The model pipeline nevertheless includes median imputation, fitted as part of the pipeline rather than as a separate pre-split transformation.

The held-out split uses the first fold of a shuffled, five-fold `StratifiedGroupKFold` split with `random_state=42` and `asteroid_id` as the group. This keeps observations of one asteroid together: the saved test partition contains **730 observations from 589 asteroids**, with **zero asteroid IDs shared** with training.

Model comparison and out-of-fold threshold selection use grouped folds on the training partition only. The held-out test partition is used for final evaluation, not for selecting the threshold. This reduces leakage between repeated observations of the same asteroid; it does not establish performance on future or independently collected data.

## Model input features

The classifier expects exactly these four features, in this order:

| Order | Feature | Description | Units |
| --- | --- | --- | --- |
| 1 | `absolute_magnitude` | Absolute magnitude (H); lower values correspond to greater intrinsic brightness. | mag |
| 2 | `estimated_diameter_min` | Lower-end estimated asteroid diameter. | km |
| 3 | `relative_velocity` | Relative velocity at the recorded close approach. | km/s |
| 4 | `miss_distance` | Distance at the recorded close approach. | km |

This order is stored in `artifacts/feature_columns.json` and validated against the exported model. The simulator's normalized visualization values are separate from these physical feature values.

## Model training and selection

The saved estimator is a scikit-learn `Pipeline` with median imputation followed by a `RandomForestClassifier`. The recorded training scikit-learn version is **1.6.1**. The fitted forest uses 300 trees, `class_weight="balanced_subsample"`, `min_samples_leaf=2`, `max_depth=None`, `max_features="sqrt"`, and `random_state=42`.

The notebook compared Logistic Regression, Decision Tree, and Random Forest pipelines using grouped cross-validation. Random Forest had the highest mean training-partition average precision among these candidates:

| Candidate | Mean average precision | Standard deviation |
| --- | ---: | ---: |
| Random Forest | 0.6659 | 0.0431 |
| Decision Tree | 0.5358 | 0.0414 |
| Logistic Regression | 0.4057 | 0.0611 |

These are cross-validation results on the training partition, not held-out test metrics or measures of real-world collision prediction.

## Cross-validation methodology

The notebook uses five-fold `StratifiedGroupKFold`, shuffled with `random_state=42` and grouped by `asteroid_id`. Model comparison is performed on the training partition. The saved comparison reports the mean and standard deviation across folds for precision, recall, F1, balanced accuracy, and average precision.

## Classification threshold selection

The saved threshold is **0.24371714953377294** (about **24.4%**). It was selected from out-of-fold probabilities generated on the training partition: among cutoffs meeting a target recall of 0.85, the notebook selected the cutoff with the highest precision.

The lower-than-default cutoff favors recall over precision. On the held-out test set, it identifies more PHA-labelled observations than the default 0.50 cutoff, while also producing more false positives. This threshold is a decision rule for the model's PHA-label score; it is not an impact-probability threshold.

## Held-out test evaluation

The following values are saved in `artifacts/model_metadata.json`. Threshold-dependent metrics use the saved threshold.

| Metric | Held-out result |
| --- | ---: |
| Precision | 0.4740 |
| Recall | 0.8488 |
| F1-score | 0.6083 |
| Balanced accuracy | 0.8615 |
| Average precision | 0.6980 |
| ROC-AUC | 0.9400 |

At the default 0.50 threshold, held-out precision is 0.6164 and recall is 0.5233. At the selected threshold, precision is lower and recall is higher. Average precision and ROC-AUC summarize ranking across thresholds; none of these metrics represents accuracy at predicting actual Earth impacts.

## Model performance and visualizations

The Model Observatory presents the saved held-out metrics, a default-versus-selected threshold comparison, the grouped cross-validation comparison, the held-out confusion counts, and a permutation-importance chart.

At the saved threshold, the held-out confusion matrix is:

| Actual label | Predicted Non-PHA | Predicted PHA |
| --- | ---: | ---: |
| Non-PHA | 563 | 81 |
| PHA | 13 | 73 |

These counts measure agreement with the dataset labels in the held-out sample. They do not describe actual collision outcomes.

## Feature importance methodology

The saved results use `sklearn.inspection.permutation_importance` on the held-out test data, scored by average precision, with 20 repeats and `random_state=42`. Each value is the mean decrease in average precision after shuffling that feature; the standard deviation is across repeats.

| Feature | Mean decrease | Standard deviation |
| --- | ---: | ---: |
| `absolute_magnitude` | 0.28906 | 0.02502 |
| `miss_distance` | 0.27667 | 0.02974 |
| `estimated_diameter_min` | 0.14417 | 0.01816 |
| `relative_velocity` | 0.07099 | 0.01771 |

This is model- and score-specific evidence about reliance on feature information. It does not show causation, feature value in nature, or physical impact risk.

## Installation and environment setup

Use Python 3.13; **Python 3.13.17** is the version verified for this project. The following commands create a virtual environment and install the repository's actual requirements.

### Windows PowerShell

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### macOS or Linux

```bash
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

The component's prebuilt frontend assets are included in the package, so Node.js is not needed to run the application. The verified frontend development environment used Node.js 24.14.1. The training notebook is Colab-oriented and uses notebook-only packages and a Colab secret; the root `requirements.txt` is for the application, not a complete notebook-reproduction environment.

## Run the application

From the repository root, activate the environment and run:

```powershell
python -m streamlit run app.py
```

If you do not activate the Windows environment, use its interpreter explicitly:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The app loads the saved model and local data. It does not train a model or call the NASA API at startup.

For frontend development, install the locked Node dependencies and run the existing scripts:

```powershell
npm --prefix .\components\streamlit-asteroid-scene\streamlit_asteroid_scene\frontend ci
npm --prefix .\components\streamlit-asteroid-scene\streamlit_asteroid_scene\frontend test
npm --prefix .\components\streamlit-asteroid-scene\streamlit_asteroid_scene\frontend run typecheck
npm --prefix .\components\streamlit-asteroid-scene\streamlit_asteroid_scene\frontend run build
```

The production build recreates `frontend/build`; restart Streamlit after rebuilding so the component assets are reloaded.

## Run tests and checks

From the repository root:

```powershell
python -m unittest discover -s tests -v
python -m pip check
npm --prefix .\components\streamlit-asteroid-scene\streamlit_asteroid_scene\frontend test
npm --prefix .\components\streamlit-asteroid-scene\streamlit_asteroid_scene\frontend run typecheck
npm --prefix .\components\streamlit-asteroid-scene\streamlit_asteroid_scene\frontend run build
```

The frontend package uses Node's built-in test runner. The Python suite uses `unittest`; no pytest installation is required.

## Scientific limitations and responsible interpretation

- The target is a simplified PHA label, not an Earth-impact outcome or collision probability.
- A PHA label does not mean impact is imminent or that an asteroid is on a collision course. A Non-PHA label does not guarantee that an asteroid is harmless or safe.
- The displayed model score is for the dataset's PHA label. No separate probability-calibration result is recorded, and the score must not be interpreted as an impact probability.
- The classifier uses four features and does not include Minimum Orbit Intersection Distance (MOID) or a full orbital solution.
- The 3D scene is conceptual and parameter-driven. It is not a physical orbital simulation, measured trajectory, or collision-risk visualization.
- The data covers the recorded 2024-2025 period and reflects observation-level labels. Further temporal and external validation is needed before generalizing performance.
- This is an educational/research project, not an official NASA assessment or operational warning system.

### Known application routing note

During final browser QA, in-app navigation between pages worked. A direct hard reload of `/model-observatory` returned the page successfully and rendered its content, but generated transient 404 requests for the nested `/_stcore/health` and `/_stcore/host-config` paths. The source of those requests was not established; they did not prevent the page from loading and were not model or prediction failures.

## Project structure

```text
.
|-- README.md
|-- app.py
|-- pages/
|   |-- 1_Threat_Simulator.py
|   |-- 2_Model_Observatory.py
|   `-- 3_About_the_Mission.py
|-- components/
|   |-- charts.py
|   |-- metrics.py
|   |-- notices.py
|   |-- theme.py
|   `-- streamlit-asteroid-scene/
|       |-- MANIFEST.in
|       |-- README.md
|       |-- LICENSE (placeholder)
|       |-- pyproject.toml
|       |-- example.py
|       `-- streamlit_asteroid_scene/
|           |-- __init__.py
|           |-- pyproject.toml
|           `-- frontend/
|               |-- package.json
|               |-- package-lock.json
|               |-- tsconfig.json
|               |-- vite.config.ts
|               |-- src/
|               |-- tests/
|               `-- build/
|-- src/
|   |-- __init__.py
|   |-- calculations.py
|   |-- config.py
|   |-- data_loader.py
|   |-- evaluation_data.py
|   |-- input_validation.py
|   |-- metadata.py
|   |-- model_service.py
|   |-- scientific_copy.py
|   `-- visualization_parameters.py
|-- artifacts/
|   |-- asteroid_classifier.joblib
|   |-- evaluation_results.json
|   |-- feature_columns.json
|   `-- model_metadata.json
|-- data/
|   `-- asteroids.csv
|-- notebooks/
|   `-- asteroid_training.ipynb
|-- tests/
|   |-- test_application_services.py
|   |-- test_data_loader.py
|   |-- test_scene_component.py
|   |-- test_scientific_safety.py
|   |-- test_simulator_inputs.py
|   |-- test_simulator_page.py
|   `-- test_visualization_parameters.py
|-- assets/
|   |-- .gitkeep
|   `-- styles.css
|-- requirements.txt
`-- .gitignore
```

## Future improvements

- Evaluate on later, independently collected observations and additional time periods.
- Assess calibration for the PHA-label score and report uncertainty appropriately.
- Investigate validated orbital features such as MOID without presenting them as impact probabilities.
- Add a separately pinned, reproducible environment for running the training notebook.
- Expand automated browser coverage and add reviewed screenshots after they are captured.

## Acknowledgements and data sources

Dataset source: NASA's Near Earth Object Web Service (NeoWs). The application and project are not affiliated with or endorsed by NASA. Thanks to the maintainers of Streamlit, scikit-learn, Pandas, NumPy, Joblib, Three.js, and the other tools used in this project.

## License

The project is licensed under the [MIT License](./LICENSE). The independently
packaged 3D scene component is also licensed under MIT; see its
[component license](./components/streamlit-asteroid-scene/LICENSE).

Third-party dependencies retain their respective licenses. Notices for the
runtime dependencies bundled with the component are provided in
[THIRD_PARTY_NOTICES](./components/streamlit-asteroid-scene/THIRD_PARTY_NOTICES).
NASA NeoWs is credited as the dataset source; this project is not affiliated
with or endorsed by NASA. The project's MIT license does not override any
applicable terms for NASA data or third-party software.
