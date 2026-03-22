import argparse

from modeling.win_probability_reward import WinProbabilityRewardModel


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Win Probability Reward Model"
    )
    
    parser.add_argument(
        "--model_type",
        type=str,
        choices=['logistic_regression', 'random_forest', 'ada_boost', 'mlp', 'knn'],
        default='random_forest',
        help="Type of model to run"
    )
    parser.add_argument(
        "--build_dataset",
        action="store_true",
        help="Flag to build the feature dataset",
    )
    parser.add_argument(
        "--data_input_path",
        type=str,
        default="data/cleaned_data/logistic_reward_dataset.parquet",
        help="Path to the input features data file if pre-built"
    )
    parser.add_argument(
        "--final_fit",
        action="store_true",
        help="Flag to indicate if final fitting should be performed"
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    reward_model = WinProbabilityRewardModel(
        model_type=args.model_type,
        build_dataset=args.build_dataset,
        data_input_path=args.data_input_path
    )
    reward_model.prepare_data()
    
    if args.final_fit:
        reward_model.final_fit()
    else:
        reward_model.fit()
        reward_model.evaluate_model(save_model=True)