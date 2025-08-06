import time
import math
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data.dataloader import DataLoader

from data import Vocabulary, load_and_prepare_data, SOS_TOKEN, EOS_TOKEN, PAD_TOKEN
from model import Encoder, Decoder, Seq2SeqModel

N_EPOCHS = 100
DATASET_SIZE = 500  # -1
GRADIENT_CLIP = 1.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT_DIR = "./checkpoint"
MODEL_FILE = os.path.join(CHECKPOINT_DIR, "model.pth")


def train(
    model: Seq2SeqModel,
    train_iterator: DataLoader,
    source_vocab: Vocabulary,
    target_vocab: Vocabulary,
):
    # Initialize weights.
    def init_weights(m):
        for name, param in m.named_parameters():
            nn.init.uniform_(param.data, -0.08, 0.08)

    model.apply(init_weights)

    optimizer = optim.Adam(model.parameters())
    TARGET_PAD_IDX = target_vocab.word2idx[PAD_TOKEN]
    criterion = nn.CrossEntropyLoss(ignore_index=TARGET_PAD_IDX)

    print("Training...")
    best_train_loss = float("inf")

    for epoch in range(N_EPOCHS):
        start_time = time.time()

        train_loss = train_epoch(model, train_iterator, optimizer, criterion)

        end_time = time.time()

        epoch_mins = int((end_time - start_time) / 60)
        epoch_secs = int((end_time - start_time) - (epoch_mins * 60))

        # Save the best model.
        if train_loss < best_train_loss:
            best_train_loss = train_loss
            if not os.path.isdir(CHECKPOINT_DIR):
                os.makedirs(CHECKPOINT_DIR)
            torch.save(model.state_dict(), MODEL_FILE)
            print(f"|---> Best model saved to {MODEL_FILE}")

        print(f"Epoch: {epoch + 1:02} | Time: {epoch_mins}m {epoch_secs}s")
        print(f"\tTrain Loss: {train_loss:.3f} | PPL: {math.exp(train_loss):7.3f}")

    print("\nTraining finished.")


def train_epoch(
    model: Seq2SeqModel,
    iterator: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
):
    model.train()
    epoch_loss = 0

    for i, batch in enumerate(iterator):
        source, target = batch
        source = source.to(DEVICE).permute(1, 0)  # LSTM expects [seq_len, batch]
        target = target.to(DEVICE).permute(1, 0)

        optimizer.zero_grad()

        output = model(source, target)

        # target shape: [target_len, batch_size]
        # output shape: [target_len, batch_size, output_dim]

        output_dim = output.shape[-1]

        output = output[1:].reshape(-1, output_dim)
        target = target[1:].reshape(-1)

        loss = criterion(output, target)
        loss.backward()

        # Clip gradients to prevent them from exploding.
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)

        optimizer.step()

        epoch_loss += loss.item()

    return epoch_loss / len(iterator)


def translate_sentence(
    sentence: str,
    model: Seq2SeqModel,
    source_vocab: Vocabulary,
    target_vocab: Vocabulary,
    device: torch.device,
    max_len=50,
):
    model.eval()

    # Pre-process the sentence.
    tokens = [token.lower() for token in sentence.split()]
    # The source sentence must be reversed, which matches the training process.
    tokens.reverse()
    tokens = [SOS_TOKEN] + tokens + [EOS_TOKEN]
    source_indexes = [
        source_vocab.word2idx.get(token, source_vocab.word2idx["<unk>"])
        for token in tokens
    ]
    source_tensor = torch.LongTensor(source_indexes).unsqueeze(1).to(device)

    # Encoder pass.
    with torch.no_grad():
        hidden, cell = model.encoder(source_tensor)

    # Decoder pass.
    target_indexes = [target_vocab.word2idx[SOS_TOKEN]]

    # The initial input to the decoder is the <sos> token
    input = torch.LongTensor([target_indexes[-1]]).to(device)

    for _ in range(max_len):
        with torch.no_grad():
            output, hidden, cell = model.decoder(input, hidden, cell)

        pred_token = output.argmax(1).item()
        target_indexes.append(pred_token)

        if pred_token == target_vocab.word2idx[EOS_TOKEN]:
            break

        input = torch.LongTensor([pred_token]).to(device)

    target_tokens = [target_vocab.idx2word[i] for i in target_indexes]

    return " ".join(target_tokens[1:-1])  # Exclude <sos> and <eos>


def main():
    train_iterator, source_vocab, target_vocab = load_and_prepare_data(
        dataset_size=DATASET_SIZE
    )

    # Build the model
    INPUT_DIM = len(source_vocab)
    OUTPUT_DIM = len(target_vocab)
    ENCODER_EMBEDDING_DIM = 64
    DECODER_EMBEDDING_DIM = 64
    HIDDEN_DIM = 512
    N_LAYERS = 2
    ENCODER_DROPOUT = 0.2
    DECODER_DROPOUT = 0.2

    encoder = Encoder(
        INPUT_DIM, ENCODER_EMBEDDING_DIM, HIDDEN_DIM, N_LAYERS, ENCODER_DROPOUT
    )
    decoder = Decoder(
        OUTPUT_DIM, DECODER_EMBEDDING_DIM, HIDDEN_DIM, N_LAYERS, DECODER_DROPOUT
    )
    model = Seq2SeqModel(encoder, decoder, DEVICE).to(DEVICE)

    train(model, train_iterator, source_vocab, target_vocab)

    model.load_state_dict(torch.load(MODEL_FILE))

    expected_sentence = "Hello!"
    translation = translate_sentence(
        expected_sentence, model, source_vocab, target_vocab, DEVICE
    )
    print("\n--- INFERENCE ---")
    print(f"Source: {expected_sentence}")
    print(f"Predicted Translation: {translation}")


if __name__ == "__main__":
    main()
