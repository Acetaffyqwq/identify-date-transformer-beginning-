import mkdt
import torch.nn as nn


class Trans:

    def __init__(self, data, in_len=30, out_len=10):
        all_characters = set()
        for a, b in data:
            all_characters.update(a)
            all_characters.update(b)
        chars = sorted(list(all_characters))  # 所有字符集

        SPECIAL_TOKENS = ["<PAD>", "<SOS>", "<EOS>"]  # 补齐，开头，结尾
        vocab = SPECIAL_TOKENS + chars

        self.char2int = {c: i for i, c in enumerate(vocab)}
        self.int2char = {i: c for i, c in enumerate(vocab)}
        self.vocab_size = len(vocab)
        self.in_len = in_len
        self.out_len = out_len

    def encode(self, data):
        encode_in = []
        encode_out = []

        for input, output in data:
            inp_encoded = [self.char2int[c] for c in input]
            inp_encoded += [self.char2int["<PAD>"]] * (self.in_len - len(inp_encoded))
            oup_encoded = (
                [self.char2int["<SOS>"]]
                + [self.char2int[c] for c in output]
                + [self.char2int["<EOS>"]]
            )

            # assert len(inp_encoded) == self.in_len
            # assert len(oup_encoded) == 12

            encode_in.append(inp_encoded)
            encode_out.append(oup_encoded)
        return encode_in, encode_out

    def decode(self, res_int):
        return [self.int2char[c] for c in res_int]


if __name__ == "__main__":
    NUM_SAMPLES = 10000
    data = mkdt.create_dataset(NUM_SAMPLES)

    trans = Trans(data)
    X_train, Y_train = trans.encode(data)

    print(len(X_train))
    print(data[:3])
    print(X_train[:3])
