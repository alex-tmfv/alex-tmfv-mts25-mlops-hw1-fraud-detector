import pandas as pd
import logging
from catboost import CatBoostClassifier

# Настройка логгера
logger = logging.getLogger(__name__)

logger.info('Importing pretrained model...')

# Import model
model = CatBoostClassifier()
model.load_model('./models/catboost.cbm')

# Define optimal threshold
model_th = 0.98
logger.info('Pretrained model imported successfully...')

# Make prediction
def make_pred(dt, path_to_file):

    # Make submission dataframe
    scores = model.predict_proba(dt)[:, 1]

    submission = pd.DataFrame({
        'index': pd.read_csv(path_to_file).index,
        'prediction': (scores > model_th).astype(int)
    })
    
    logger.info('Prediction complete for file: %s', path_to_file)

    # Return proba for positive class
    return submission, scores


def get_topk_feature_importances(feature_names, k=5):
    """
    Возвращает top-k важностей фич в формате {feature: importance}.
    """
    try:
        importances = model.get_feature_importance()
        s = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(k)
        return {str(f): float(v) for f, v in s.items()}
    except Exception as e:
        logger.warning('Could not compute feature importances: %s', e)
        return {}
