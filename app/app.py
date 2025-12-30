import os
import sys
import json
import pandas as pd
import time
import logging
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from datetime import datetime
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath('./src'))
from preprocessing import load_train_data, run_preproc
from scorer import make_pred, get_topk_feature_importances

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/app/logs/service.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ProcessingService:
    def __init__(self):
        logger.info('Initializing ProcessingService...')
        self.input_dir = '/app/input'
        self.output_dir = '/app/output'
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.input_dir, exist_ok=True)
        self.train = load_train_data()
        logger.info('Service initialized')

    def process_single_file(self, file_path):
        try:
            logger.info('Processing file: %s', file_path)
            input_df = pd.read_csv(file_path).drop(columns=['name_1', 'name_2', 'street', 'post_code'])

            logger.info('Starting preprocessing')
            processed_df = run_preproc(self.train, input_df)
            
            logger.info('Making prediction')
            submission, scores = make_pred(processed_df, file_path)
            
            logger.info('Preparing submission file')
            output_filename = "sample_submission.csv"
            output_path = os.path.join(self.output_dir, output_filename)
            submission.to_csv(output_path, index=False)
            logger.info('Predictions saved to: %s', output_path)
            
            # 1) json файл с топ-5 feature importances используемой модели, где key – название фичи, value – значение фичи.
            top5 = get_topk_feature_importances(list(processed_df.columns), k=5)
            if top5:
                fi_path = os.path.join(self.output_dir, 'feature_importances_top5.json')
                with open(fi_path, 'w', encoding='utf-8') as f:
                    json.dump(top5, f, ensure_ascii=False, indent=2)
                logger.info('Feature importances saved to: %s', fi_path)
            else:
                logger.warning('Feature importances are empty (skipping json)')

            # 2) png файл с графиком плотности распределения предсказанных моделью скоров

            plt.figure()
            plt.hist(scores, bins=50, density=True)
            plt.title('Predicted score distribution')
            plt.xlabel('score')
            plt.ylabel('density')
            plt.tight_layout()
            plot_path = os.path.join(self.output_dir, 'score_density.png')
            plt.savefig(plot_path, dpi=150)
            plt.close()
            logger.info('Score density plot saved to: %s', plot_path)

        except Exception as e:
            logger.error('Error processing file %s: %s', file_path, e, exc_info=True)
            return



class FileHandler(FileSystemEventHandler):
    def __init__(self, service):
        self.service = service

    def on_created(self, event):
        if not event.is_directory and event.src_path.endswith(".csv"):
            logger.debug('New file detected: %s', event.src_path)
            self.service.process_single_file(event.src_path)

if __name__ == "__main__":
    logger.info('Starting ML scoring service...')
    service = ProcessingService()
    observer = Observer()
    observer.schedule(FileHandler(service), path=service.input_dir, recursive=False)
    observer.start()
    logger.info('File observer started')
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info('Service stopped by user')
        observer.stop()
    observer.join()