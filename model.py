import torch
import torch.nn as nn
import random


class Encoder(nn.Module):
    """
    Encodes the source sequence into a context vector.
    """

    def __init__(self, input_dim, embedding_dim, hidden_dim, n_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, embedding_dim)
        self.rnn = nn.LSTM(embedding_dim, hidden_dim, n_layers, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, source):
        # source shape: [source_len, batch_size]
        embedded = self.dropout(self.embedding(source))
        # embedded shape: [source_len, batch_size, embedding_dim]

        outputs, (hidden, cell) = self.rnn(embedded)
        # outputs shape: [source_len, batch_size, hidden_dim * n_directions]
        # hidden, cell shape: [n_layers * n_directions, batch_size, hidden_dim]

        return hidden, cell


class Decoder(nn.Module):
    """
    Decodes the context vector to produce the target sequence.
    """

    def __init__(self, output_dim, embedding_dim, hidden_dim, n_layers, dropout):
        super().__init__()
        self.output_dim = output_dim
        self.embedding = nn.Embedding(output_dim, embedding_dim)
        self.rnn = nn.LSTM(embedding_dim, hidden_dim, n_layers, dropout=dropout)
        self.fc_out = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input, hidden, cell):
        # input shape: [batch_size]
        # hidden, cell shape: [n_layers * n_directions, batch_size, hidden_dim]
        input = input.unsqueeze(0)
        # input shape: [1, batch_size]

        embedded = self.dropout(self.embedding(input))
        # embedded shape: [1, batch_size, embedding_dim]

        output, (hidden, cell) = self.rnn(embedded, (hidden, cell))
        # output shape: [seq_len, batch_size, hidden_dim * n_directions]
        # hidden, cell shape: [n_layers * n_directions, batch_size, hidden_dim]
        # seq_len is 1

        prediction = self.fc_out(output.squeeze(0))
        # prediction shape: [batch_size, output_dim]

        return prediction, hidden, cell


class Seq2SeqModel(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, source, target, teacher_forcing_ratio=0.5):
        # source shape: [len, batch_size]
        # target shape: [target_len, batch_size]

        batch_size = target.shape[1]
        target_len = target.shape[0]
        target_vocab_size = self.decoder.output_dim

        # Tensor to store decoder outputs.
        outputs = torch.zeros(target_len, batch_size, target_vocab_size).to(self.device)

        # Encoder forward pass.
        hidden, cell = self.encoder(source)

        # First input to the decoder is the <SOS> token.
        input = target[0, :]

        for t in range(1, target_len):
            output, hidden, cell = self.decoder(input, hidden, cell)
            outputs[t] = output

            # Decide if we are going to use teacher forcing or not.
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1)

            # If teacher forcing, use actual next token as next input.
            # If not, use predicted token.
            input = target[t] if teacher_force else top1

        return outputs
