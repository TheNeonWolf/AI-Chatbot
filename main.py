import os
import json
import random

import nltk
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


class ChatbotModel(nn.Module):

    def __init__(self, input_size, output_size):
        super(ChatbotModel, self).__init__()

        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)

        return x

class ChatbotAssistant:

    def __init__(self, intents_path, function_mappings = None, confidence_threshold=0.65):
        self.model = None
        self.intents_path = intents_path

        self.documents = []
        self.vocabulary = []
        self.intents = []
        self.intents_responses = {}

        if not 0 <= confidence_threshold <= 1:
            raise ValueError(
                "Confidence threshold must be between 0 and 1."
            )

        self.confidence_threshold = confidence_threshold

        self.fallback_response = (
            "Sorry, I'm not sure I understand that question. "
            "Could you try rephrasing it? "
            "I can help with programming, Python and AI topics."
        )

        self.function_mappings = function_mappings

        self.X = None
        self.y = None

    @staticmethod
    def tokenize_and_lemmatize(text):
        lemmatizer = nltk.WordNetLemmatizer()
        words = nltk.word_tokenize(text)
        words = [lemmatizer.lemmatize(word.lower()) for word in words]
        return words

    def bag_of_words(self, words):
        word_set = set(words)
        return [
            1 if word in word_set else 0
            for word in self.vocabulary
        ]

    def parse_intents(self):

        if not os.path.isfile(self.intents_path):
            raise FileNotFoundError(
                f"Intent file not found: {self.intents_path}"
            )

        self.documents = []
        self.vocabulary = []
        self.intents = []
        self.intents_responses = {}

        with open(
            self.intents_path,
            "r",
            encoding="utf-8"
        ) as file:

            intents_data = json.load(file)

        intent_list = intents_data.get("intents", [])

        if not intent_list:
            raise ValueError("No intents found in JSON file.")

        for intent in intent_list:

            tag = intent.get("tag")
            patterns = intent.get("patterns")
            responses = intent.get("responses")

            if not isinstance(tag, str) or not tag.strip():
                raise ValueError("Every intent needs a valid tag.")

            if tag in self.intents:
                raise ValueError(f"Duplicate intent tag: {tag}")

            if not isinstance(patterns, list) or not patterns:
                raise ValueError(f"Intent '{tag}' has no patterns.")

            if not isinstance(responses, list):
                raise ValueError(
                    f"Intent '{tag}' has invalid responses."
                )

            self.intents.append(tag)
            self.intents_responses[tag] = responses

            for pattern in patterns:

                if not isinstance(pattern, str):
                    raise ValueError(
                        f"Invalid pattern in intent '{tag}'."
                    )

                pattern_words = self.tokenize_and_lemmatize(
                    pattern
                )

                if not pattern_words:
                    continue

                self.vocabulary.extend(pattern_words)

                self.documents.append(
                    (pattern_words, tag)
                )

        self.vocabulary = sorted(set(self.vocabulary))

        if not self.vocabulary or not self.documents:
            raise ValueError("No valid training data found.")

        print(f"Loaded {len(self.intents)} intents.")
        print(f"Vocabulary size: {len(self.vocabulary)}")
        print(f"Training patterns: {len(self.documents)}")

    def prepare_data(self):

        if not self.documents or not self.vocabulary:
            raise RuntimeError(
                "Parse intents before preparing training data."
            )
        
        bags = []
        indices = []

        tag_indices = {
            tag: index
            for index, tag in enumerate(self.intents)
        }

        for words, tag in self.documents:

            bag = self.bag_of_words(words)

            intent_index = tag_indices[tag]

            bags.append(bag)
            indices.append(intent_index)

        self.X = np.asarray(
            bags,
            dtype=np.float32
        )

        self.y = np.asarray(
            indices,
            dtype=np.int64
        )

        print(f"Training data shape: {self.X.shape}")
        print(f"Labels shape: {self.y.shape}")

    def train_model(self, batch_size, lr, epochs):

        if self.X is None or self.y is None:
            raise RuntimeError(
                "Prepare training data before training."
            )

        if len(self.X) == 0:
            raise ValueError("Training dataset is empty.")

        if batch_size <= 0 or epochs <= 0 or lr <= 0:
            raise ValueError(
                "Batch size, epochs and learning rate must be positive."
            )

        X_tensor = torch.tensor(
            self.X,
            dtype=torch.float32
        )

        y_tensor = torch.tensor(
            self.y,
            dtype=torch.long
        )

        dataset = TensorDataset(
            X_tensor,
            y_tensor
        )

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True
        )

        self.model = ChatbotModel(
            self.X.shape[1],
            len(self.intents)
        )

        criterion = nn.CrossEntropyLoss()

        optimizer = optim.Adam(
            self.model.parameters(),
            lr=lr
        )

        self.model.train()

        for epoch in range(epochs):
            running_loss = 0.0

            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                output = self.model(batch_X)

                loss = criterion(
                    output,
                    batch_y
                )

                loss.backward()
                optimizer.step()

                running_loss += (
                    loss.item() * batch_X.size(0)
                )

            epoch_loss = running_loss / len(dataset)

            print(
                f"Epoch: {epoch + 1}/{epochs} | "
                f"Loss: {epoch_loss:.4f}"
            )

        self.model.eval()

        print("Training completed!")

    def save_model(self, model_path):

        if self.model is None:
            raise RuntimeError(
                "Train the model before saving it."
            )

        checkpoint = {

            "model_state_dict": self.model.state_dict(),

            "vocabulary": self.vocabulary,

            "intents": self.intents,

            "intents_responses": self.intents_responses,

            "input_size": len(self.vocabulary),

            "output_size": len(self.intents)

        }

        os.makedirs(
            os.path.dirname(os.path.abspath(model_path)),
            exist_ok=True
        )

        torch.save(
            checkpoint,
            model_path
        )

        print(f"Model saved to {model_path}")

    def load_model(self, model_path):

        if not os.path.isfile(model_path):
            raise FileNotFoundError(
                f"Model file not found: {model_path}"
            )

        checkpoint = torch.load(
            model_path,
            map_location="cpu",
            weights_only=True
        )

        required_keys = [
            "model_state_dict",
            "vocabulary",
            "intents",
            "intents_responses",
            "input_size",
            "output_size"
        ]

        for key in required_keys:
            if key not in checkpoint:
                raise ValueError(
                    f"Invalid checkpoint: missing '{key}'."
                )

        self.vocabulary = checkpoint["vocabulary"]

        self.intents = checkpoint["intents"]

        self.intents_responses = (
            checkpoint["intents_responses"]
        )

        input_size = checkpoint["input_size"]
        output_size = checkpoint["output_size"]

        if (
            len(self.vocabulary) != input_size
            or len(self.intents) != output_size
        ):
            raise ValueError(
                "Checkpoint dimensions do not match metadata."
            )

        self.model = ChatbotModel(
            input_size,
            output_size
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        print("Model loaded successfully!")


    def process_message(self, input_message):

        if self.model is None:
            raise RuntimeError(
                "Load or train the chatbot model first."
            )

        if not isinstance(input_message, str):
            raise TypeError("Message must be a string.")

        if not input_message.strip():
            return self.fallback_response

        words = self.tokenize_and_lemmatize(
            input_message
        )

        vocabulary_set = set(self.vocabulary)

        known_words = [
            word for word in words
            if word in vocabulary_set
        ]

        if not known_words:
            return self.fallback_response

        # Step 3: Convert to Bag of Words
        bag = self.bag_of_words(words)

        if not any(bag):
            return self.fallback_response

        bag_tensor = torch.tensor(
            [bag],
            dtype=torch.float32
        )

        self.model.eval()

        with torch.no_grad():
            predictions = self.model(bag_tensor)

            probabilities = torch.softmax(
                predictions,
                dim=1
            )

            confidence, predicted = torch.max(
                probabilities,
                dim=1
            )

        confidence = confidence.item()

        if confidence < self.confidence_threshold:
            return self.fallback_response

        predicted_class_index = predicted.item()

        predicted_intent = self.intents[
            predicted_class_index
        ]

        if (
            self.function_mappings
            and predicted_intent in self.function_mappings
        ):

            function_result = (
                self.function_mappings[predicted_intent]()
            )

            if function_result is not None:
                return function_result

        # Step 8: Return response
        responses = self.intents_responses.get(
            predicted_intent,
            []
        )

        if responses:
            return random.choice(responses)

        return self.fallback_response