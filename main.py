from data.generate_data import generate_dataset
from train import run_train
from test import evaluate


if __name__ == '__main__':
    generate_dataset()
    best = run_train()
    print('Best val acc', best)
    evaluate()
