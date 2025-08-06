import torch
from collections import Counter
from torch.utils.data import Dataset, DataLoader
import kagglehub
from kagglehub import KaggleDatasetAdapter

UNK_TOKEN = "<unk>"  # Unknown word
PAD_TOKEN = "<pad>"  # Padding
SOS_TOKEN = "<sos>"  # Start of Sequence
EOS_TOKEN = "<eos>"  # End of Sequence


class Vocabulary:
    """
    Manages the mapping between words and numerical indices.
    """

    def __init__(self, counter, specials, min_freq=1):
        self.word2idx = {token: i for i, token in enumerate(specials)}
        self.idx2word = {i: token for i, token in enumerate(specials)}

        for word, count in counter.items():
            if count >= min_freq:
                if word not in self.word2idx:
                    idx = len(self.word2idx)
                    self.word2idx[word] = idx
                    self.idx2word[idx] = word

    def __len__(self):
        return len(self.word2idx)

    def string_to_indices(self, s):
        tokens = s.lower().split()
        return [self.word2idx.get(token, self.word2idx[UNK_TOKEN]) for token in tokens]

    def indices_to_string(self, indices):
        return " ".join([self.idx2word.get(idx, UNK_TOKEN) for idx in indices])


class Seq2SeqDataset(Dataset):
    """
    Dataset for handling sequence pairs.
    """

    def __init__(
        self,
        source_sentences,
        target_sentences,
        source_vocab,
        target_vocab,
        reverse_source=True,
    ):
        self.source_sentences = source_sentences
        self.target_sentences = target_sentences
        self.source_vocab = source_vocab
        self.target_vocab = target_vocab
        self.reverse_source = reverse_source

    def __len__(self):
        return len(self.source_sentences)

    def __getitem__(self, idx):
        source = self.source_sentences[idx]
        target = self.target_sentences[idx]

        source_indices = self.source_vocab.string_to_indices(source)
        if self.reverse_source:
            source_indices.reverse()

        target_indices = self.target_vocab.string_to_indices(target)

        # Add Start-of-Sequence (SOS) and End-of-Sequence (EOS) tokens to every sentence.
        source_indices = (
            [self.source_vocab.word2idx[SOS_TOKEN]]
            + source_indices
            + [self.source_vocab.word2idx[EOS_TOKEN]]
        )
        target_indices = (
            [self.target_vocab.word2idx[SOS_TOKEN]]
            + target_indices
            + [self.target_vocab.word2idx[EOS_TOKEN]]
        )

        return torch.tensor(source_indices), torch.tensor(target_indices)


def collate_fn(batch):
    """
    Pads sequences in a batch to the same length.
    """
    sources, targets = zip(*batch)

    # This assumes load_and_prepare_data has been called.
    global source_vocab, target_vocab

    source_lengths = [len(s) for s in sources]
    target_lengths = [len(t) for t in targets]

    padded_sources = torch.full(
        (len(sources), max(source_lengths)),
        source_vocab.word2idx[PAD_TOKEN],
        dtype=torch.long,
    )
    padded_targets = torch.full(
        (len(targets), max(target_lengths)),
        target_vocab.word2idx[PAD_TOKEN],
        dtype=torch.long,
    )

    for i, s in enumerate(sources):
        end = source_lengths[i]
        padded_sources[i, :end] = s[:end]

    for i, t in enumerate(targets):
        end = target_lengths[i]
        padded_targets[i, :end] = t[:end]

    return padded_sources, padded_targets


def load_and_prepare_data(dataset_size=1_000):
    # Load dataset.
    ds = kagglehub.load_dataset(
        KaggleDatasetAdapter.HUGGING_FACE,
        "rajpulapakura/english-to-french-small-dataset",
        "english_french.csv",
    )
    source_sentences = [row for row in ds["English"][:dataset_size]]
    target_sentences = [row for row in ds["French"][:dataset_size]]

    # Build vocabularies.
    source_counter = Counter(" ".join(source_sentences).lower().split())
    target_counter = Counter(" ".join(target_sentences).lower().split())

    specials = [PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN]

    global source_vocab, target_vocab
    source_vocab = Vocabulary(source_counter, specials)
    target_vocab = Vocabulary(target_counter, specials)

    print(f"Source vocabulary size: {len(source_vocab)}")
    print(f"Target vocabulary size: {len(target_vocab)}")

    # Create Dataset and DataLoader.
    dataset = Seq2SeqDataset(
        source_sentences, target_sentences, source_vocab, target_vocab
    )
    loader = DataLoader(dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)

    return loader, source_vocab, target_vocab
