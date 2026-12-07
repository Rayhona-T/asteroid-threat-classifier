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
