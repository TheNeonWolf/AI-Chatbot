"""Manually train the chatbot and save chatbot_model.pth.

Usage:  python train.py [--epochs 200] [--batch-size 8] [--lr 0.001]
Training is never triggered automatically by the API.
"""

import argparse
from pathlib import Path

import torch

from api.service import ensure_nltk_resources
from main import ChatbotAssistant

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Train the chatbot model.")
    parser.add_argument("--intents", default=str(ROOT / "intents.json"))
    parser.add_argument("--output", default=str(ROOT / "chatbot_model.pth"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=None,
                        help="Fix the random seed for reproducible training.")
    parser.add_argument("--remove-punctuation", action="store_true")
    parser.add_argument("--remove-stop-words", action="store_true")
    args = parser.parse_args()

    ensure_nltk_resources()
    if args.seed is not None:
        torch.manual_seed(args.seed)
    # The chosen preprocessing is saved in the checkpoint and reused at
    # inference, so training and serving always match.
    assistant = ChatbotAssistant(
        args.intents,
        remove_punctuation=args.remove_punctuation,
        remove_stop_words=args.remove_stop_words,
    )
    assistant.parse_intents()
    assistant.prepare_data()
    assistant.train_model(
        batch_size=args.batch_size, lr=args.lr, epochs=args.epochs
    )
    assistant.save_model(args.output)


if __name__ == "__main__":
    main()

