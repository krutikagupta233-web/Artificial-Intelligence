import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

CUSTOM_CNN_IMG_SIZE = (64, 64)
MOBILENET_IMG_SIZE = (96, 96)

NUM_CLASSES = 43
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001
TEST_SIZE = 0.2
RANDOM_STATE = 42

TRAIN_CSV = os.path.join(DATA_DIR, "Train.csv")
TEST_CSV = os.path.join(DATA_DIR, "Test.csv")
META_CSV = os.path.join(DATA_DIR, "Meta.csv")

CUSTOM_MODEL_PATH = os.path.join(MODELS_DIR, "traffic_cnn.keras")
PRETRAINED_MODEL_PATH = os.path.join(MODELS_DIR, "traffic_mobilenet.keras")
LEGACY_MODEL_PATH = os.path.join(BASE_DIR, "traffic_classifier.h5")

HISTORY_PATH = os.path.join(RESULTS_DIR, "training_history.json")
METRICS_PATH = os.path.join(RESULTS_DIR, "test_metrics.json")
PREDICTIONS_PATH = os.path.join(RESULTS_DIR, "test_predictions.csv")

CLASS_NAMES = {
    0: "Speed limit (20km/h)",
    1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)",
    5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)",
    7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)",
    9: "No passing",
    10: "No passing >3.5 tons",
    11: "Right-of-way at intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles >3.5 tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve left",
    20: "Dangerous curve right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of all limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing >3.5 tons",
}
