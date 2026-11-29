import argparse


def main():
    parser = argparse.ArgumentParser(description="Spot-ify smart parking project.")
    parser.add_argument(
        "command",
        choices=["preprocess", "train", "evaluate", "app"],
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--subset", type=int, default=None)
    args = parser.parse_args()

    if args.command == "preprocess":
        from preprocessing.extract_spaces import preprocess
        from config import RAW_DATASET_DIR, PROCESSED_DATASET_DIR
        result = preprocess(RAW_DATASET_DIR, PROCESSED_DATASET_DIR, args.limit)
        print(result)
    elif args.command == "train":
        from training.train import train
        train(epochs=args.epochs, subset=args.subset)
    elif args.command == "evaluate":
        from training.evaluate import evaluate
        evaluate()
    elif args.command == "app":
        import subprocess
        subprocess.run([
            "streamlit", "run", "application/app.py",
            "--server.headless=true",
        ], check=True)


if __name__ == "__main__":
    main()
