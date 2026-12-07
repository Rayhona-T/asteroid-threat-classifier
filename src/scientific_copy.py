APPLICATION_TITLE = "Asteroid Threat Classifier"
PHA_CLASSIFICATION = "PHA classification"
NON_PHA_CLASSIFICATION = "Non-PHA classification"
PHA_SCORE_LABEL = "PHA model score"

GLOBAL_SCIENTIFIC_DISCLAIMER = (
    "This application classifies NASA's potentially hazardous asteroid (PHA) label "
    "for observations in the supplied dataset. Its model score is not a collision "
    "probability or a measure of actual impact risk. This is not an official NASA "
    "assessment or an operational warning system."
)

ABOUT_METHODOLOGY = (
    "The exported Random Forest pipeline is used as provided, with its saved feature "
    "configuration and classification threshold. The application uses the supplied "
    "static asteroid dataset and does not request live NASA API data."
)
