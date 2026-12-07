APPLICATION_TITLE = "Asteroid Threat Classifier"
PHA_CLASSIFICATION = "PHA classification"
NON_PHA_CLASSIFICATION = "Non-PHA classification"
PHA_SCORE_LABEL = "PHA-class probability (model output)"

GLOBAL_SCIENTIFIC_DISCLAIMER = (
    "The model predicts a simplified NASA potentially hazardous asteroid (PHA) "
    "classification from the supplied dataset. Any probability shown describes the "
    "model's estimate for that label, not the physical probability of an Earth impact. "
    "PHA does not mean an asteroid is on a collision course or that impact is imminent; "
    "Non-PHA does not guarantee it is harmless or safe. This is an educational/research "
    "tool, not an official NASA assessment or operational warning system."
)

MODEL_SCORE_EXPLANATION = (
    "The displayed probability is the classifier's estimate for the dataset's PHA "
    "label; it is not a physical collision probability."
)
CLASSIFICATION_THRESHOLD_EXPLANATION = (
    "PHA classification is assigned when the model's PHA-class probability meets or "
    "exceeds the threshold saved in model_metadata.json."
)
PHA_RESULT_LIMITATION = (
    "A PHA classification is not a collision-course determination and does not mean "
    "impact is imminent."
)
NON_PHA_RESULT_LIMITATION = (
    "A Non-PHA classification does not establish that the asteroid is harmless or safe."
)

ABOUT_METHODOLOGY = (
    "The exported Random Forest pipeline is used as provided, with its saved feature "
    "configuration and classification threshold. The application uses the supplied "
    "static asteroid dataset and does not request live NASA API data."
)

FEATURE_DESCRIPTIONS = {
    "absolute_magnitude": {
        "label": "Absolute magnitude (H, mag)",
        "units": "mag",
        "meaning": "Absolute magnitude (H) recorded for the asteroid.",
    },
    "estimated_diameter_min": {
        "label": "Estimated minimum diameter (km)",
        "units": "km",
        "meaning": "The dataset's lower-end estimated asteroid diameter.",
    },
    "relative_velocity": {
        "label": "Relative velocity (km/s)",
        "units": "km/s",
        "meaning": "Relative velocity at the recorded close approach.",
    },
    "miss_distance": {
        "label": "Miss distance (km)",
        "units": "km",
        "meaning": "Distance at the recorded close approach.",
    },
}

PERMUTATION_IMPORTANCE_EXPLANATION = (
    "Permutation importance measures how much the held-out average-precision score "
    "decreases when one feature's values are shuffled. A larger decrease means this "
    "trained model relied more on that feature's information for this score. It is "
    "model-specific, does not establish causation, and does not measure physical "
    "impact risk."
)

ABOUT_PROJECT_PURPOSE = (
    "This educational/research project explores a saved classifier's predictions of "
    "the dataset's simplified potentially hazardous asteroid (PHA) labels. It is not "
    "an operational assessment or warning system."
)
ABOUT_DATA_SOURCE = (
    "The training notebook retrieves Near-Earth Object observations from NASA's "
    "Near Earth Object Web Service (NeoWs). This application reads the repository's "
    "static CSV; it does not call NeoWs or require an API key at runtime."
)
ABOUT_GROUPING_EXPLANATION = (
    "Asteroids can have multiple close-approach observations. Grouping by asteroid "
    "ID keeps all observations for one asteroid in a single partition, preventing "
    "the same asteroid from appearing in both training and held-out test data."
)
ABOUT_THRESHOLD_EXPLANATION = (
    "The saved threshold is a decision cutoff for the model's PHA-class score, not "
    "an impact-probability threshold. It was selected from training-partition "
    "out-of-fold predictions to meet the recorded recall target, then maximize "
    "precision among qualifying cutoffs."
)
