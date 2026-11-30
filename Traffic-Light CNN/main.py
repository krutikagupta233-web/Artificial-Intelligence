import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def main():
    parser = argparse.ArgumentParser(
        description="Traffic Sign Recognition — CNN + MobileNetV2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
            Examples:
            python main.py train                        # Train MobileNetV2 (default)
            python main.py train --model cnn            # Train custom CNN
            python main.py train --model mobilenet --epochs 20
            python main.py evaluate                     # Evaluate on test set
            python main.py predict path/to/sign.jpg    # Predict single image
            python main.py app                          # Launch Streamlit dashboard
        """,
    )
    subparsers = parser.add_subparsers(dest="command")

    # train
    t = subparsers.add_parser("train", help="Train the model")
    t.add_argument("--model", choices=["cnn", "mobilenet"], default="mobilenet",
                   help="Model architecture (default: mobilenet)")
    t.add_argument("--epochs", type=int, default=15, help="Max epochs (default: 15)")
    t.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32)")
    t.add_argument("--no-fine-tune", action="store_true",
                   help="Skip MobileNetV2 fine-tuning phase")

    # evaluate
    e = subparsers.add_parser("evaluate", help="Evaluate on test set and save metrics")
    e.add_argument("--model-path", default=None, help="Path to a specific .keras/.h5 model")

    # predict
    p = subparsers.add_parser("predict", help="Predict a single image")
    p.add_argument("image", help="Path to the image file")
    p.add_argument("--model-path", default=None, help="Path to a specific .keras/.h5 model")
    p.add_argument("--top-k", type=int, default=5, help="Top-K predictions (default: 5)")

    # app
    subparsers.add_parser("app", help="Launch Streamlit dashboard")

    args = parser.parse_args()

    if args.command == "train":
        from src.train import train
        train(
            model_type=args.model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            fine_tune=not args.no_fine_tune,
        )

    elif args.command == "evaluate":
        from src.evaluate import evaluate_model
        evaluate_model(model_path=args.model_path)

    elif args.command == "predict":
        from src.predict import predict_single, load_prediction_model
        model = load_prediction_model(args.model_path)
        results = predict_single(args.image, model=model, top_k=args.top_k)
        print(f"\nPredictions for: {args.image}\n{'─'*55}")
        for i, r in enumerate(results, 1):
            bar = "█" * int(r["confidence"] * 20)
            print(f"  {i}. [{r['class_id']:2d}] {r['class_name']:<40} {bar} {r['confidence']*100:5.2f}%")

    elif args.command == "app":
        os.system("streamlit run app.py")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
